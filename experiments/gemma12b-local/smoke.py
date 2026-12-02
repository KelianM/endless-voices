"""Record offline compatibility checks for the downloaded Gemma 12B checkpoint."""

import importlib.metadata
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

ROOT = Path("outputs/gemma12b-local-v1")
MODEL = Path("data/local/hub/models--mlx-community--gemma-4-12B-it-4bit/snapshots/"
             "73bcf09092aa277861d5a191b989b666f7f32e8f")


def main():
    """Save prompts, completions and performance measurements for short requests."""
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    started = time.monotonic()
    model, tokenizer = load(str(MODEL))
    report = {
        "model": str(MODEL), "load_seconds": time.monotonic() - started,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("mlx", "mlx-lm", "transformers")},
        "has_tool_calling": tokenizer.has_tool_calling, "results": [],
    }
    cases = [
        ("What is 2 + 2? Reply with only the number.", 0),
        ("Write one sentence spoken by a weary spaceship mechanic.", 0),
        ("Write one sentence spoken by a weary spaceship mechanic.", 0.7),
        ("Translate into French: The spaceship is ready.", 0),
    ]
    for prompt, temperature in cases:
        mx.random.seed(42)
        mx.reset_peak_memory()
        messages = [{"role": "user", "content": prompt}]
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        started = time.monotonic()
        row = {"messages": messages, "temperature": temperature, "response": "",
               "rendered": tokenizer.decode(ids), "max_tokens": 128}
        for i, token in enumerate(stream_generate(
                model, tokenizer, prompt=ids, max_tokens=128,
                sampler=make_sampler(temp=temperature))):
            if i == 0:
                row["first_token_seconds"] = time.monotonic() - started
            row["response"] += token.text
        row.update(elapsed_seconds=time.monotonic() - started,
                   output_tokens=token.generation_tokens, finish_reason=token.finish_reason,
                   prompt_tps=token.prompt_tps, generation_tps=token.generation_tps,
                   peak_memory_bytes=mx.get_peak_memory())
        report["results"].append(row)
        ROOT.mkdir(exist_ok=True, parents=True)
        (ROOT / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
