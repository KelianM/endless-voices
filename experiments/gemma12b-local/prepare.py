"""Select saved dialogue prompts and preserve their historical 31B comparisons."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("outputs/generator-benchmark-8192-v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/gemma12b-local-v1"))
    args = parser.parse_args()
    source, output = args.source, args.output
    if any((output / name).exists() for name in ("inputs.json", "selection.json")):
        raise ValueError("Prepared inputs already exist; choose another output directory")
    prompts = read(source / "prompts.json")
    records = read(source / "records.json")
    groups = defaultdict(list)
    baselines = {}
    for prompt in prompts:
        sid = prompt["sample_id"]
        result = read(source / "gemma31b" / f"{sid}.result.json")
        if result["status"] != "ok":
            continue
        baselines[sid] = result
        groups[records[sid]["metadata"]["conversation_id"]].append(sid)
    if len(groups) != 15:
        raise ValueError("Expected the historical benchmark's 15 conversation groups")
    chosen = [ids[0] for ids in groups.values()]
    later = [ids[-1] for ids in groups.values() if len(ids) > 1]
    while len(chosen) < 20:
        counts = Counter(records[sid]["metadata"]["identity"] for sid in chosen)
        sid = min(later, key=lambda sid: (
            counts[records[sid]["metadata"]["identity"]], sid))
        chosen.append(sid)
        later.remove(sid)
    by_id = {prompt["sample_id"]: prompt for prompt in prompts}
    inputs = [{
        "sample_id": sid,
        "messages": by_id[sid]["messages"],
        "metadata": records[sid]["metadata"],
        "target": records[sid]["messages"][-1]["content"],
        "baseline_result": baselines[sid],
    } for sid in chosen]
    paths = [source / name for name in ("prompts.json", "records.json", "selection.json")]
    paths += [source / "gemma31b" / "settings.json"]
    paths += [source / "gemma31b" / f"{sid}.result.json" for sid in chosen]
    selection = {
        "source": str(source.resolve()),
        "ids": chosen,
        "selection_rule": (
            "First successful prompt in source order from each of 15 conversation groups, "
            "then five final turns from groups with multiple prompts. Each extra turn uses "
            "the least represented available identity, breaking ties by sample ID."
        ),
        "identity_counts": dict(Counter(row["metadata"]["identity"] for row in inputs)),
        "conversation_count": len(groups),
        "source_sha256": {str(path.resolve()): digest(path) for path in paths},
        "preparation_script_sha256": digest(Path(__file__)),
        "baseline_settings": read(source / "gemma31b" / "settings.json"),
        "caveats": [
            "Historical 31B timing is not a matched runtime measurement; software versions "
            "and system load may differ. Timing excludes loading and has no first-token metric.",
            "Peak memory is cumulative MLX allocation, not total process or system memory.",
            "Saved prompts use static context and do not evaluate current retrieval tools.",
            "Twenty turns cover fifteen conversation groups; repeated turns are not "
            "independent observations.",
            "The historical target is preserved verbatim. Targets may represent a different "
            "continuation boundary from generated responses and are not a quality score.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("inputs.json", inputs), ("selection.json", selection)):
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "scenes": len(inputs),
                      "identity_counts": selection["identity_counts"]}))


if __name__ == "__main__":
    main()
