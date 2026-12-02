"""Share inference accounting and local cache configuration across callers."""

import json
import time
import urllib.error

from endless_voices.artifacts import read_json as read
from endless_voices.artifacts import write_json as save


def quantize_full_history(caches, full_cache_type, *, bits=8, group_size=64):
    """Convert full-history caches while preserving all other cache objects."""
    return [
        c.to_quantized(bits=bits, group_size=group_size) if type(c) is full_cache_type else c
        for c in caches
    ]


def local_cache(model, cfg, row):
    """Build the configured KV cache for a single model request."""
    cache_options = {
        "kv_bits": cfg.get("kv_bits"),
        "kv_group_size": cfg.get("kv_group_size", 64),
        "quantized_kv_start": cfg.get("quantized_kv_start", 0),
    }
    if cfg.get("kv_scope") == "full_history":
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        caches = quantize_full_history(
            make_prompt_cache(model),
            KVCache,
            bits=cfg["kv_bits"],
            group_size=cfg.get("kv_group_size", 64),
        )
        cache_options = {"prompt_cache": caches}
        row["cache_types"] = [type(c).__name__ for c in caches]
    return cache_options


def hosted_request(root, path, body, key, budget, timeout_seconds, *, on_event=None):
    """Record one paid generation request and reserve its cost before sending."""
    from endless_voices import providers

    if on_event is not None:
        body = {**body, "stream": True}
    model = body["model"]
    if budget is not None and model not in providers.RATES:
        raise ValueError("No price configured for this model; cannot enforce a dollar budget")
    reserved = 0.0
    for request in root.rglob("*.request.json") if budget is not None else []:
        result = request.with_name(request.name.replace(".request.", ".result."))
        cost = read(result).get("estimated_cost_usd") if result.exists() else None
        amount = read(request)["reservation_usd"] if cost is None else cost
        if amount is None:
            raise ValueError("Earlier requests have unknown costs; cannot enforce a dollar budget")
        reserved += amount
    reserve = providers.reservation(body) if model in providers.RATES else None
    if budget is not None and reserved + reserve > budget:
        raise ValueError("Hosted screen budget exhausted")
    save(path.parent / (path.name + ".request.json"), {"body": body, "reservation_usd": reserve})
    row = {"sample_id": path.name, "status": "failed", "response": ""}
    started = time.monotonic()
    try:
        response = (providers.send(body, key, timeout_seconds) if on_event is None else
                    providers.stream(body, key, timeout_seconds, on_event))
        row.update(
            api_response=response,
            estimated_cost_usd=providers.charge(model, response),
            response=providers.text(model, response),
        )
        providers.validate(model, response, allow_tools=bool(body.get("tools")))
        row["status"] = "ok"
    except urllib.error.HTTPError as error:
        row["error"] = f"HTTP {error.code}"
        try:
            message = json.loads(error.read()).get("error", {}).get("message")
            if isinstance(message, str):
                row["error"] += ": " + message
        except (ValueError, AttributeError):
            pass
    except Exception as error:
        row["error"] = str(error) or type(error).__name__
    row["elapsed_seconds"] = time.monotonic() - started
    save(path.parent / (path.name + ".result.json"), row)
    return row
