"""Generate matched static continuations and save latency and memory measurements."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from endless_voices.inference import local_cache


ROOT = Path("outputs/gemma12b-local-v1")
MODEL = Path("data/local/hub/models--mlx-community--gemma-4-12B-it-4bit/snapshots/"
             "73bcf09092aa277861d5a191b989b666f7f32e8f")


def save(path, value):
    """Write a JSON artifact."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    """Run the selected fixed prompts without retrieval or network access."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    folder = ROOT / "gemma12b"
    folder.mkdir(exist_ok=True)
    cfg = {"path": str(MODEL), "temperature": 0, "enable_thinking": False,
           "max_output_tokens": 1024, "max_input_tokens": 8192,
           "prefill_step_size": 64, "kv_scope": "full_history", "kv_bits": 8,
           "kv_group_size": 64, "quantized_kv_start": 0}
    inputs = json.loads((ROOT / "inputs.json").read_text())
    settings = {**cfg, "versions": {name: importlib.metadata.version(name)
                                    for name in ("mlx", "mlx-lm", "transformers")},
                "inputs_sha256": hashlib.sha256((ROOT / "inputs.json").read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    settings_path = folder / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Settings changed; use a fresh output directory")
    save(settings_path, settings)
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    started = time.monotonic()
    model, tokenizer = load(str(MODEL))
    print("Loaded in", round(time.monotonic() - started, 2), "seconds", flush=True)
    for record in inputs[:args.limit]:
        path = folder / (record["sample_id"] + ".result.json")
        if path.exists():
            continue
        ids = tokenizer.apply_chat_template(record["messages"], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False)
        row = {"sample_id": record["sample_id"], "status": "failed", "response": "",
               "prompt_tokens": len(ids)}
        started = time.monotonic()
        mx.reset_peak_memory()
        mx.random.seed(42)
        try:
            if len(ids) > cfg["max_input_tokens"]:
                raise ValueError("Prompt exceeds input budget; no truncation")
            for i, token in enumerate(stream_generate(
                    model, tokenizer, prompt=ids, max_tokens=cfg["max_output_tokens"],
                    sampler=make_sampler(temp=0), prefill_step_size=64,
                    **local_cache(model, cfg, row))):
                if i == 0:
                    row["first_token_seconds"] = time.monotonic() - started
                row["response"] += token.text
                row.update(output_tokens=token.generation_tokens, finish_reason=token.finish_reason,
                           prompt_tps=token.prompt_tps, generation_tps=token.generation_tps)
                if mx.get_peak_memory() > 20_000_000_000:
                    raise MemoryError("20 GB experiment ceiling exceeded")
                if time.monotonic() - started > 600:
                    raise TimeoutError("600 second trial ceiling exceeded")
            if row.get("finish_reason") != "stop":
                raise ValueError("Output limit reached")
            if not row["response"].strip():
                raise ValueError("Empty continuation")
            row["status"] = "ok"
        except Exception as error:
            row["error"] = str(error)
        row.update(elapsed_seconds=time.monotonic() - started,
                   peak_memory_bytes=mx.get_peak_memory())
        save(path, row)
        print(record["sample_id"], row["status"], round(row["elapsed_seconds"], 2),
              row.get("output_tokens"), flush=True)
        if row["peak_memory_bytes"] > 20_000_000_000:
            break


if __name__ == "__main__":
    main()
