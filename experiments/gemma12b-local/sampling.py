"""Retry the repetitive Hai continuation at the playground sampling temperature."""

import json
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from smoke import MODEL, ROOT

from endless_voices.inference import local_cache


def main():
    """Save a sampled diagnostic without replacing the greedy benchmark failure."""
    destination = ROOT / "sampling.json"
    if destination.exists():
        raise ValueError("Sampling diagnostic already exists")
    sid = "first-contact-hai-l93-ba31c7ea"
    record = next(row for row in json.loads((ROOT / "inputs.json").read_text())
                  if row["sample_id"] == sid)
    cfg = json.loads((ROOT / "gemma12b/settings.json").read_text())
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    model, tokenizer = load(str(MODEL))
    ids = tokenizer.apply_chat_template(record["messages"], tokenize=True,
                                        add_generation_prompt=True, enable_thinking=False)
    mx.random.seed(42)
    row = {"sample_id": sid, "temperature": 0.7, "seed": 42, "response": "",
           "max_tokens": 1024, "prompt_tokens": len(ids)}
    started = time.monotonic()
    for token in stream_generate(model, tokenizer, prompt=ids, max_tokens=1024,
                                 sampler=make_sampler(temp=0.7), prefill_step_size=64,
                                 **local_cache(model, cfg, row)):
        row["response"] += token.text
        if time.monotonic() - started > 600:
            raise TimeoutError("600 second diagnostic limit exceeded")
    row.update(elapsed_seconds=time.monotonic() - started, finish_reason=token.finish_reason,
               output_tokens=token.generation_tokens, peak_memory_bytes=mx.get_peak_memory())
    destination.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
