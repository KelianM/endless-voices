"""Compare repetition across sampling seeds and attention-cache precision."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from smoke import MODEL, ROOT

from endless_voices.inference import local_cache


def save(path, value):
    """Write a diagnostic result as JSON."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    """Run the two failed prompts under eight conditions without altering weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "repetition")
    args = parser.parse_args()
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Download the checkpoint first: {args.model}")
    folder = args.output
    folder.mkdir(exist_ok=True)
    inputs = json.loads((ROOT / "inputs.json").read_text())
    ids = ["first-contact-hai-l93-ba31c7ea", "commander-hines-harmony-talks-l1949-c618f244"]
    cfg = json.loads((ROOT / "gemma12b/settings.json").read_text())
    settings = {
        "model": str(args.model), "sample_ids": ids, "max_tokens": 1024,
        "conditions": [[0, 42], [0.7, 7], [0.7, 42], [0.7, 123]],
        "cache_modes": ["kv8", "native"], "prefill_step_size": 64,
        "enable_thinking": False,
        "versions": {n: importlib.metadata.version(n) for n in ("mlx", "mlx-lm", "transformers")},
        "inputs_sha256": hashlib.sha256((ROOT / "inputs.json").read_bytes()).hexdigest(),
    }
    path = folder / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("Diagnostic settings changed")
    save(path, settings)
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    model, tokenizer = load(str(args.model))
    print("Model loaded", flush=True)
    for temperature, seed in settings["conditions"]:
        for sid in ids:
            record = next(r for r in inputs if r["sample_id"] == sid)
            prompt = tokenizer.apply_chat_template(record["messages"], tokenize=True,
                                                   add_generation_prompt=True,
                                                   enable_thinking=False)
            for cache_mode in settings["cache_modes"]:
                path = folder / f"{sid}-t{temperature}-s{seed}-{cache_mode}.json"
                if path.exists():
                    continue
                gc.collect()
                mx.clear_cache()
                mx.reset_peak_memory()
                mx.random.seed(seed)
                row = {"sample_id": sid, "temperature": temperature, "seed": seed,
                       "cache_mode": cache_mode, "response": "", "tokens": [],
                       "prompt_tokens": len(prompt), "status": "failed"}
                options = local_cache(model, cfg, row) if cache_mode == "kv8" else {}
                started = time.monotonic()
                try:
                    for token in stream_generate(
                            model, tokenizer, prompt=prompt, max_tokens=1024,
                            sampler=make_sampler(temp=temperature), prefill_step_size=64,
                            **options):
                        row["response"] += token.text
                        row["tokens"].append(token.token)
                        row["finish_reason"] = token.finish_reason
                        if mx.get_peak_memory() > 20_000_000_000:
                            raise MemoryError("20 GB diagnostic ceiling exceeded")
                        if time.monotonic() - started > 180:
                            raise TimeoutError("180 second diagnostic ceiling exceeded")
                    row["status"] = "ok" if row["finish_reason"] == "stop" else "output_limit"
                except Exception as error:
                    row["error"] = str(error)
                row.update(elapsed_seconds=time.monotonic() - started,
                           output_tokens=len(row["tokens"]), peak_memory_bytes=mx.get_peak_memory())
                save(path, row)
                print(sid, temperature, seed, cache_mode, row["status"],
                      row["output_tokens"], round(row["elapsed_seconds"], 2), flush=True)
                del options
                if row["status"] == "failed":
                    raise RuntimeError(row["error"])


if __name__ == "__main__":
    main()
