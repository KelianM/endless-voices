"""Compare cached and full-prefix predictions on the short repetitive prompt."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from smoke import MODEL, ROOT


def main():
    """Save next-token agreement while replaying one shared generated prefix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-prefill", action="store_true")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "cache-check-prefill.json" if args.split_prefill else "cache-check.json"
    path = args.output or ROOT / "repetition" / name
    if path.exists():
        raise ValueError("Cache comparison already exists")
    mx.set_memory_limit(20_000_000_000)
    mx.set_cache_limit(256_000_000)
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Download the checkpoint first: {args.model}")
    model, tokenizer = load(str(args.model))
    messages = [{"role": "user", "content":
                 "Write one sentence spoken by a weary spaceship mechanic."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False)
    cache = make_prompt_cache(model)
    if args.split_prefill:
        model(mx.array([prompt[:-1]]), cache=cache)
        mx.eval([c.state for c in cache])
    generated, steps = [], []
    for index in range(64):
        initial = prompt[-1:] if args.split_prefill else prompt
        current = initial if index == 0 else generated[-1:]
        cached = model(mx.array([current]), cache=cache)[0, -1]
        full = model(mx.array([prompt + generated]))[0, -1]
        cached_id = mx.argmax(cached - mx.logsumexp(cached, keepdims=True)).item()
        full_id = mx.argmax(full - mx.logsumexp(full, keepdims=True)).item()
        steps.append({"step": index, "cached_token": cached_id, "full_prefix_token": full_id,
                      "max_absolute_logit_difference": mx.max(mx.abs(
                          cached.astype(mx.float32) - full.astype(mx.float32))).item()})
        generated.append(cached_id)
        if cached_id in tokenizer.eos_token_ids:
            break
    independent = []
    for _ in range(64):
        logits = model(mx.array([prompt + independent]))[0, -1]
        token = mx.argmax(logits - mx.logsumexp(logits, keepdims=True)).item()
        independent.append(token)
        if token in tokenizer.eos_token_ids:
            break
    report = {"model": str(args.model), "messages": messages, "cache": "native", "steps": steps,
              "split_prefill": args.split_prefill,
              "independent_full_prefix_response": tokenizer.decode(independent),
              "same_argmax_steps": sum(s["cached_token"] == s["full_prefix_token"] for s in steps),
              "response": tokenizer.decode(generated),
              "method": "Both paths see the same prefix; the cached path chooses each next token."}
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
