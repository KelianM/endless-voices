"""Protect streamed replies, native evidence and failed-turn recovery."""

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from endless_voices import providers
from endless_voices.inference import hosted_request
from endless_voices.play import session
from endless_voices.play.server import handler, page
from endless_voices.view_samples import viewer_data

FIXTURE = Path(__file__).parent / "fixtures/contracts/manifest.json"


def events(*values):
    return BytesIO(b"".join(b"data: " + json.dumps(value).encode() + b"\r\n\r\n"
                           for value in values))


def test_openai_stream_shows_text_and_keeps_native_evidence():
    """Dropping encrypted reasoning would break the next native tool turn."""
    output = [{"type": "reasoning", "encrypted_content": "private"},
              {"type": "function_call", "call_id": "one", "name": "get_history",
               "arguments": '{"depth": 1}'}]
    final = {"status": "completed", "output": output, "usage": {"input_tokens": 12}}
    emitted = []
    response = providers.collect_stream(events(
        {"type": "response.output_item.added", "item": output[0]},
        {"type": "response.output_text.delta", "delta": "Looking up the mission."},
        {"type": "response.completed", "response": final}), False, emitted.append)
    assert response == final
    assert emitted == [{"type": "status", "message": "Thinking"},
                       {"type": "text_delta", "text": "Looking up the mission."}]
    assert "private" not in json.dumps(emitted)


def test_anthropic_stream_retains_signatures_tool_arguments_and_usage():
    """Signed thinking must survive continuation without becoming visible dialogue."""
    emitted = []
    response = providers.collect_stream(events(
        {"type": "message_start", "message": {"content": [], "usage": {"input_tokens": 12}}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "thinking_delta", "thinking": "private"}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "signature_delta", "signature": "signed"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "tool_use", "id": "one", "name": "get_history", "input": {}}},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "input_json_delta", "partial_json": '{"depth":'}},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "input_json_delta", "partial_json": ' 2}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
         "usage": {"output_tokens": 8}},
        {"type": "message_stop"}), True, emitted.append)
    providers.validate("claude-sonnet-5-5", response, allow_tools=True)
    assert response["content"][0] == {
        "type": "thinking", "thinking": "private", "signature": "signed"}
    assert providers.tool_calls("claude-sonnet-5-5", response)[0]["arguments"] == {"depth": 2}
    assert response["usage"] == {"input_tokens": 12, "output_tokens": 8}
    assert "private" not in json.dumps(emitted)
    assert "signed" not in json.dumps(emitted)


@pytest.mark.parametrize("anthropic", [False, True])
def test_partial_provider_stream_is_not_a_completed_turn(anthropic):
    """A disconnected stream must not commit a partial reply to the conversation."""
    with pytest.raises(ValueError, match="before completion"):
        providers.collect_stream(events({"type": "ping"}), anthropic, lambda event: None)
    with pytest.raises(ValueError, match="overloaded"):
        providers.collect_stream(events({"type": "error", "error": {"message": "overloaded"}}),
                                 anthropic, lambda event: None)


def test_interrupted_stream_keeps_its_spending_reservation(tmp_path, monkeypatch):
    """A retry must not spend money already reserved by an interrupted paid stream."""
    calls = []

    def interrupted(body, key, timeout, emit):
        calls.append(body)
        emit({"type": "text_delta", "text": "Partial reply"})
        raise ValueError("Provider stream ended before completion")

    monkeypatch.setattr(providers, "stream", interrupted)
    body = providers.payload("gpt-6-luna", [{"role": "system", "content": "Scene"}])
    budget = providers.reservation({**body, "stream": True}) * 1.5
    emitted = []
    result = hosted_request(tmp_path, tmp_path / "first", body, "test", budget, 10,
                            on_event=emitted.append)
    assert result["status"] == "failed"
    assert emitted == [{"type": "text_delta", "text": "Partial reply"}]
    assert json.loads((tmp_path / "first.request.json").read_text())["body"]["stream"]
    with pytest.raises(ValueError, match="budget exhausted"):
        hosted_request(tmp_path, tmp_path / "retry", body, "test", budget, 10,
                       on_event=emitted.append)
    assert len(calls) == 1


def test_failed_followup_keeps_last_completed_conversation(tmp_path, monkeypatch):
    """Retrying a failed reply must not duplicate the player's turn or lose earlier evidence."""
    data, datasets = viewer_data(FIXTURE)
    data["live"] = {"models": [{"id": "gpt-6-luna"}]}
    retrieval = SimpleNamespace(history_count=0, tool_schemas=[],
                                initial_messages=lambda: datasets["train"].prompt(0))
    monkeypatch.setattr(datasets["train"], "retrieval_session", lambda *args: retrieval)
    monkeypatch.setattr(providers, "load_key", lambda *args: "test")
    app = session.PlaySession(data, datasets, {"context": {}}, tmp_path, None)
    app.database = object()
    bodies = []

    def request(root, path, body, *args, **kwargs):
        bodies.append(body)
        if len(bodies) == 2:
            return {"status": "failed", "error": "Disconnected"}
        return {"status": "ok", "estimated_cost_usd": .001, "api_response": {
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": "The clerk replies."}]}]}}

    monkeypatch.setattr(session, "hosted_request", request)
    payload = {"model": "gpt-6-luna", "sample_id": "fixture-train"}
    result = app.reply(payload)
    body = json.dumps(app.sessions[result["session_id"]]["body"])
    payload.update(session_id=result["session_id"], text="When do you open?")
    with pytest.raises(ValueError, match="Disconnected"):
        app.reply(payload)
    assert json.dumps(app.sessions[result["session_id"]]["body"]) == body
    app.reply(payload)
    assert json.dumps(bodies[-1]).count("When do you open?") == 1
    assert datasets["train"].target(0) not in json.dumps(bodies)


def test_http_events_are_flushed_before_reply_finishes():
    """Buffering events until completion would hide tool activity during generation."""
    class Output(BytesIO):
        def flush(self):
            self.flushed = self.getvalue()

    output = Output()

    def reply(request, emit):
        emit({"type": "tool_start", "id": "one"})
        assert b'"tool_start"' in output.flushed
        raise ValueError("Archive unavailable")

    cls = handler(SimpleNamespace(reply=reply), "secret")
    instance = object.__new__(cls)
    instance.path = "/continue"
    instance.server = SimpleNamespace(server_port=8765)
    instance.headers = {"Host": "127.0.0.1:8765", "X-Viewer-Token": "secret",
                        "Content-Length": "2"}
    instance.rfile = BytesIO(b"{}")
    instance.wfile = output
    instance.send_response = lambda *args: None
    instance.send_header = lambda *args: None
    instance.end_headers = lambda: None
    instance.do_POST()
    received = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [event["type"] for event in received] == ["tool_start", "error"]
    assert received[-1]["message"] == "Archive unavailable"
    output.seek(0)
    output.truncate()
    instance.headers["Origin"] = "https://unrelated.example"
    instance.do_POST()
    assert output.getvalue() == b"{}"


def test_game_page_preserves_literal_scene_text():
    """A scene containing an HTML delimiter must not execute as part of the game UI."""
    hostile = '</script><script>alert("scene")</script>'
    rendered = page({"samples": [{"text": hostile}]})
    assert hostile not in rendered
    payload = rendered.split('<script id="samples-data" type="application/json">')[1]
    assert json.loads(payload.split('</script>')[0])["samples"][0]["text"] == hostile
