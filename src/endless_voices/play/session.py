"""Run interactive scene conversations independently of benchmark orchestration."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from endless_voices import providers
from endless_voices.context_generation import (
    dynamic_messages,
    local_tool_results,
    open_database,
    tool_loop,
)
from endless_voices.inference import hosted_request


class PlaySession:
    """Keep native provider conversations and eligible retrieval sessions in memory."""

    def __init__(self, data, datasets, config, output, budget):
        self.data, self.config, self.output, self.budget = data, config, output, budget
        self.scenes = {row["metadata"]["id"]: (dataset, i)
                       for dataset in datasets.values() for i, row in enumerate(dataset)}
        self.samples = {row["metadata"]["id"]: row for row in data["samples"]}
        self.sessions = {}
        self.database = self.worker = None
        self.local_model = None
        self.local_configs = {name: json.loads(Path(path).read_text())
                              for name, path in config.get("local_configs", {}).items()}
        self.models = {m["id"] for m in data.get("live", {}).get("models", [])}

    def reply(self, request, emit=lambda event: None):
        """Continue a server-owned conversation, saving every hosted request."""
        if not isinstance(request, dict):
            raise ValueError("Expected a conversation request")
        settings = self.config["context"]
        model, sid = request["model"], request["sample_id"]
        if sid not in self.samples:
            raise ValueError("Unknown scene")
        local = self.local_configs.get(model)
        if model not in self.models:
            raise ValueError("Model is not available in this viewer")
        limit = (min(local["max_input_tokens"],
                     local["context_ceiling"] - local["max_output_tokens"]) if local else None)
        text = request.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Reply must be text")
        session_id = request.get("session_id")
        state = self.sessions.get(session_id)
        if session_id and (state is None or (state["sample_id"], state["model"]) != (sid, model)):
            raise ValueError("Conversation does not belong to this scene and model")
        choices = self.samples[sid]["player_choices"]
        if state is None and request.get("run_index") is None and choices and not text.strip():
            raise ValueError("Choose a reply or write your own response")
        emit({"type": "status", "message": "Opening the scene archive"})
        key = None if local else providers.load_key(Path(".env"), model)
        if self.database is None:
            self.database = open_database(settings)
        if not local:
            self.stop_worker()
        if local and (self.local_model != model or self.worker.poll() is not None):
            self.stop_worker()
            from transformers import AutoTokenizer
            self.local_tokenizer = AutoTokenizer.from_pretrained(
                local["path"], local_files_only=True, **local.get("tokenizer_options", {}))
            self.worker = subprocess.Popen([
                self.config.get("local_python", "data/local/screen-env/bin/python"),
                "-u", "-m", "endless_voices.play.worker",
                self.config["local_configs"][model]], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                     "HF_HUB_OFFLINE": "1"})
            self.local_model = model
        if state is None:
            dataset, index = self.scenes[sid]
            session = dataset.retrieval_session(index, self.database)
            messages = dynamic_messages(session.initial_messages(), session.history_count)
            messages[0]["content"] += (
                "\n\nThis is an interactive scene. Continue from the player's latest words or "
                "actions, keeping established characters and events consistent. Leave room "
                "for the player's next decision; do not choose the player's response. "
                "The starting mission conditions are fixed. Narrated actions do not change "
                "the underlying game state or unlock new retrieval evidence.")
            run_index = request.get("run_index")
            if run_index is None and choices and text.strip():
                messages[-1]["content"] = "\n\n".join(
                    part for part in (choices["prefix"], text.strip()) if part)
                text = ""
            if run_index is not None:
                if type(run_index) is not int or not 0 <= run_index < len(self.data["runs"]):
                    raise ValueError("Unknown saved run")
                saved = self.data["runs"][run_index]["responses"].get(sid)
                if not saved or saved["status"] != "ok" or not saved.get("response"):
                    raise ValueError("This run has no completed response for the scene")
                messages.append({"role": "assistant", "content": saved["response"]})
                if not text.strip():
                    raise ValueError("Enter a reply to continue a saved conversation")
            state = {"sample_id": sid, "model": model, "session": session,
                     "body": messages if local else providers.payload(
                         model, messages, tools=session.tool_schemas)}
            session_id = uuid4().hex
        elif not text.strip():
            raise ValueError("Enter a reply")
        body = deepcopy(state["body"])
        if text.strip():
            messages = body if local else (
                body["messages"] if providers.is_anthropic(model) else body["input"])
            # Scene prefixes can end in a user message; avoid consecutive user turns.
            if messages and messages[-1].get("role") == "user" and isinstance(
                    messages[-1].get("content"), str):
                messages[-1]["content"] += "\n\nPlayer response: " + text.strip()
            else:
                messages.append({"role": "user", "content": text.strip()})
        folder = self.output / uuid4().hex
        folder.mkdir(parents=True)
        rows, trace = [], {}

        def ask(candidate, turn):
            emit({"type": "generation", "turn": turn, "local": bool(local)})
            if local:
                self.worker.stdin.write(json.dumps(
                    {"messages": candidate, "tools": state["session"].tool_schemas}) + "\n")
                self.worker.stdin.flush()
                line = self.worker.stdout.readline()
                if not line:
                    raise ValueError("Local model worker stopped; restart the conversation")
                result = json.loads(line)
                if "error" in result:
                    raise ValueError(result["error"])
                return result["response"], result["calls"]
            row = hosted_request(self.output, folder / str(turn), candidate, key,
                                 self.budget, self.config.get("api_timeout_seconds", 1800),
                                 on_event=emit)
            rows.append(row)
            if row["status"] != "ok":
                raise ValueError(row.get("error", "Hosted request failed"))
            response = row["api_response"]
            return response, providers.tool_calls(model, response)

        def fits(candidate):
            if local:
                return len(self.local_tokenizer.apply_chat_template(
                    candidate, tools=state["session"].tool_schemas, tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)) <= limit
            return True

        body, response = tool_loop(
            state["session"], body, ask,
            local_tool_results if local else providers.with_tool_results, fits, trace,
            selected_ids=state.get("selected_ids", ()), emit=emit, max_turns=16)
        if local:
            body.append(response)
        elif providers.is_anthropic(model):
            body["messages"].append({"role": "assistant", "content": response["content"]})
        else:
            body["input"].extend(response["output"])
        result = {"session_id": session_id,
                  "response": response["content"] if local else providers.text(model, response),
                  "retrieval": trace,
                  "usage": response.get("usage", {}),
                  "tool_calls": sum(len(t["calls"]) for t in trace["turns"]),
                  "cost_usd": (sum(r["estimated_cost_usd"] for r in rows)
                               if all(r.get("estimated_cost_usd") is not None for r in rows)
                               else None)}
        (folder / "conversation.json").write_text(json.dumps(
            {**result, "sample_id": sid, "model": model, "body": body, "retrieval": trace},
            ensure_ascii=False, indent=2))
        state["body"] = body
        state["selected_ids"] = trace["selected_scene_ids"]
        self.sessions[session_id] = state
        return result

    def stop_worker(self):
        """Release the previously loaded local model."""
        if self.worker is not None:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            self.worker = None
            self.local_model = None
