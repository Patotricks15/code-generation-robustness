"""Run the expanded static-only study and save derived measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from audit import DATA_HASH, MODEL, REVISION, infer, load_sample, summarize

FIELDS = ("syntax_valid", "entry_point_present", "ended_with_eos")


def sample_holdout(path: Path, count: int, seed: int) -> list[dict]:
    pilot = {r["task_id"] for r in load_sample(path, 8, 2026)}
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected dataset hash")
    frame = pd.read_parquet(path)
    frame = frame[~frame["task_id"].isin(pilot)]
    if count < 1 or count > len(frame):
        raise ValueError("Invalid holdout sample size")
    return frame.sample(n=count, random_state=seed).to_dict("records")


def paired_effects(rows: list[dict], bootstrap_seed: int = 2026,
                   replicates: int = 10000) -> dict:
    if replicates < 1:
        raise ValueError("Bootstrap replicates must be positive")
    if any(type(row["iterative"]) is not bool or
           any(type(row[field]) is not bool for field in FIELDS) for row in rows):
        raise ValueError("Conditions and static signals must be booleans")
    summarize(rows, 0, 1)  # Reject duplicates and incomplete pairs.
    groups: dict[str, dict[bool, dict]] = {}
    for row in rows:
        groups.setdefault(row["task_id"], {})[row["iterative"]] = row
    tasks = sorted(groups)
    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, len(tasks), size=(replicates, len(tasks)))
    output = {}
    for field in FIELDS:
        differences = np.array([int(groups[t][True][field]) - int(groups[t][False][field])
                                for t in tasks])
        bounds = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
        output[field] = {
            "difference": float(differences.mean()),
            "bootstrap_95_percentile": [float(x) for x in bounds],
            "improved": int((differences == 1).sum()),
            "worsened": int((differences == -1).sum()),
            "unchanged": int((differences == 0).sum()),
        }
    return output


def derived(rows: list[dict], limit: int) -> list[dict]:
    keys = ("task_id", "entry_point", "iterative", "syntax_valid", "entry_point_present",
            "direct_self_call", "ended_with_eos")
    return [{**{key: row[key] for key in keys}, "max_new_tokens": limit} for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/test.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--items", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    items = sample_holdout(args.data, args.items, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers

    metadata = {
        "model": MODEL, "revision": REVISION, "dataset_sha256": DATA_HASH,
        "sample_seed": args.seed, "excluded_pilot_seed": 2026,
        "excluded_pilot_size": 8, "sample_size": args.items,
        "token_limits": [192, 384], "batch_size": args.batch_size,
        "threads": args.threads, "decoding": "greedy", "device": "cpu", "dtype": "float32",
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "pandas": pd.__version__,
        "numpy": np.__version__, "functional_tests_executed": False,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for limit in metadata["token_limits"]:
        rows = infer(items, args.batch_size, args.threads, limit)
        measurements = derived(rows, limit)
        (args.output / f"observations-{limit}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in measurements))
        report = {"summary": summarize(measurements, args.seed, limit),
                  "paired_effects": paired_effects(measurements)}
        (args.output / f"summary-{limit}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
