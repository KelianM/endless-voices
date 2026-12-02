"""Check native retrieval calls with a hidden destination in a synthetic scene."""

import json
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from smoke import MODEL, ROOT

from endless_voices.context_generation import (
    local_tool_response,
    local_tool_results,
    tool_loop,
)
from endless_voices.retrieval import RetrievalSession


class Session:
    """Provide one retrievable note with an otherwise unavailable destination."""

    def __init__(self):
        self.trace = []

    @property
    def tool_schemas(self):
        return [schema for schema in RetrievalSession.tool_schemas.fget(self)
                if schema["function"]["name"] == "read_context"]

    def call_tool(self, name, arguments):
        if name != "read_context" or arguments != {"ids": ["courier-note"]}:
            raise ValueError("Read courier-note by its ID")
        self.trace.append({"name": name, "arguments": arguments})
        return [{"id": "courier-note", "scene_id": "courier-note", "kind": "history",
                 "text": "Mara must deliver the parcel to Pell Station."}]


def main():
    """Save native calls, tool results and the final sentence."""
    destination = ROOT / "tools.json"
    if destination.exists():
        raise ValueError("Tool results already exist")
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    model, tokenizer = load(str(MODEL))
    session = Session()
    messages = [{"role": "system", "content": "Write a game dialogue continuation."},
                {"role": "user", "content": "Read the scene courier-note, then write one "
                 "sentence in which Mara names the destination from that note. "
                 "Do not guess the destination."}]
    report = {"messages": messages, "trace": {}, "requests": [], "status": "failed"}
    started = time.monotonic()

    def render(conversation):
        return tokenizer.apply_chat_template(
            conversation, tools=session.tool_schemas, tokenize=True,
            add_generation_prompt=True, enable_thinking=False)

    def ask(conversation, turn):
        response = ""
        for token in stream_generate(model, tokenizer, prompt=render(conversation),
                                     max_tokens=256, sampler=make_sampler(temp=0)):
            response += token.text
        report["requests"].append({"turn": turn, "raw_response": response,
                                   "finish_reason": token.finish_reason})
        if token.finish_reason != "stop":
            raise ValueError("Output limit reached")
        return local_tool_response(tokenizer, response)

    try:
        mx.random.seed(42)
        _, response = tool_loop(session, messages, ask, local_tool_results,
                                lambda conversation: len(render(conversation)) <= 4096,
                                report["trace"], max_turns=4)
        report["response"] = response["content"]
        passed = session.trace and "Pell Station" in response["content"]
        report["status"] = "ok" if passed else "failed"
    except Exception as error:
        report["error"] = str(error)
    report.update(elapsed_seconds=time.monotonic() - started,
                  peak_memory_bytes=mx.get_peak_memory(), calls=session.trace)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
