"""Keep one local model in a separate inference process."""

import json
import sys
from pathlib import Path

from endless_voices.context_generation import local_tool_response


def local_worker(config_path):
    """Keep one cached MLX model loaded while serving native assistant turns."""
    protocol = sys.stdout
    sys.stdout = sys.stderr
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    from endless_voices.inference import local_cache

    cfg = json.loads(Path(config_path).read_text())
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    model, tokenizer = load(cfg["path"], tokenizer_config={
        "trust_remote_code": False, **cfg.get("tokenizer_options", {})})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            prompt = tokenizer.apply_chat_template(
                request["messages"], tools=request["tools"], tokenize=True,
                add_generation_prompt=True, enable_thinking=False)
            if len(prompt) > min(cfg["max_input_tokens"],
                                 cfg["context_ceiling"] - cfg["max_output_tokens"]):
                raise ValueError("Local conversation exceeds its input budget")
            text, last = "", None
            for last in stream_generate(
                    model, tokenizer, prompt=prompt, max_tokens=cfg["max_output_tokens"],
                    sampler=make_sampler(temp=0.7),
                    prefill_step_size=cfg.get("prefill_step_size", 64),
                    **local_cache(model, cfg, {})):
                text += last.text
            if last is None or last.finish_reason != "stop":
                raise ValueError("Local model reached its output limit")
            response, calls = local_tool_response(tokenizer, text)
            print(json.dumps({"response": response, "calls": calls}), file=protocol, flush=True)
        except Exception as error:
            print(json.dumps({"error": str(error)}), file=protocol, flush=True)


if __name__ == "__main__":
    local_worker(sys.argv[1])
