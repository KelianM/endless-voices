"""Export six blinded dialogue comparisons for qualitative review."""

import argparse
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/gemma12b-local-v1"))
    args = parser.parse_args()
    records = json.loads((args.root / "inputs.json").read_text())
    rng = random.Random(42)
    packets, key = {}, {}
    for index in [0, 3, 4, 13, 14, 15]:
        record = records[index]
        sid = record["sample_id"]
        result = json.loads((args.root / "gemma12b" / f"{sid}.result.json").read_text())
        baseline = record["baseline_result"]
        if result["status"] != "ok" or baseline["status"] != "ok":
            raise ValueError(f"Both candidates must be complete: {sid}")
        candidates = [("gemma12b", result["response"]),
                      ("gemma31b", baseline["response"])]
        rng.shuffle(candidates)
        name = f"pair-{len(packets) + 1:02d}.json"
        packets[name] = {
            "sample_id": sid,
            "messages": record["messages"],
            "target": record["target"],
            "A": candidates[0][1],
            "B": candidates[1][1],
        }
        key[name] = {"sample_id": sid, "input_index": index,
                     "A": candidates[0][0], "B": candidates[1][0]}
    output = args.root / "review"
    output.mkdir(exist_ok=False)
    for name, value in {**packets, "key.json": key}.items():
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    print(f"Exported {len(packets)} blinded pairs to {output}; mappings are in key.json.")


if __name__ == "__main__":
    main()
