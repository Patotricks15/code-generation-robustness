"""Verify and plot the expanded study's published static measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import summarize
from study import FIELDS, paired_effects


def load_verified(path: Path) -> tuple[dict, list[list[dict]], list[dict]]:
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata["functional_tests_executed"] is not False:
        raise ValueError("Unexpected functional-testing flag")
    all_rows, reports = [], []
    for limit in metadata["token_limits"]:
        rows = [json.loads(line) for line in (path / f"observations-{limit}.jsonl").read_text().splitlines()]
        keys = {"task_id", "entry_point", "iterative", "syntax_valid", "entry_point_present",
                "direct_self_call", "ended_with_eos", "max_new_tokens"}
        if any(row.keys() != keys or row["max_new_tokens"] != limit for row in rows):
            raise ValueError("Unexpected observation")
        report = json.loads((path / f"summary-{limit}.json").read_text())
        expected = {"summary": summarize(rows, metadata["sample_seed"], limit),
                    "paired_effects": paired_effects(rows)}
        if report != expected or report["summary"]["conditions"]["original"]["n"] != metadata["sample_size"]:
            raise ValueError("Summary does not match observations")
        if any(report["summary"][key] != metadata[key] for key in ("model", "revision", "dataset_sha256")):
            raise ValueError("Summary and metadata disagree")
        all_rows.append(rows)
        reports.append(report)
    if len(all_rows) != 2 or metadata["token_limits"][0] >= metadata["token_limits"][1]:
        raise ValueError("Expected two increasing token limits")
    if {r["task_id"] for r in all_rows[0]} != {r["task_id"] for r in all_rows[1]}:
        raise ValueError("Token-limit runs contain different tasks")
    for rows in all_rows:
        names: dict[str, set[str]] = {}
        for row in rows:
            names.setdefault(row["task_id"], set()).add(row["entry_point"])
        if any(len(value) != 1 for value in names.values()):
            raise ValueError("A task has inconsistent entry points")
    if {(r["task_id"], r["entry_point"]) for r in all_rows[0]} != {
            (r["task_id"], r["entry_point"]) for r in all_rows[1]}:
        raise ValueError("Token-limit runs contain different entry points")
    return metadata, all_rows, reports


def plot(metadata: dict, reports: list[dict], output: Path) -> None:
    labels = ("Valid AST", "Requested name", "EOS observed")
    fig, (ax, effect) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    y = np.arange(len(FIELDS))
    colors = ("#28788c", "#e68b45")
    for j, (limit, report) in enumerate(zip(metadata["token_limits"], reports, strict=True)):
        conditions = report["summary"]["conditions"]
        for k, condition in enumerate(("original", "iterative")):
            values = [conditions[condition][field] / metadata["sample_size"] for field in FIELDS]
            offset = (j * 2 + k - 1.5) * 0.18
            ax.barh(y + offset, values, height=0.16, color=colors[j],
                    alpha=1 if k == 0 else .45, label=f"{limit}: {condition}")
        means = [report["paired_effects"][field]["difference"] for field in FIELDS]
        bounds = [report["paired_effects"][field]["bootstrap_95_percentile"] for field in FIELDS]
        positions = y + (j - .5) * .18
        effect.hlines(positions, [bound[0] for bound in bounds],
                      [bound[1] for bound in bounds], color=colors[j])
        effect.plot(means, positions, "o", color=colors[j], label=f"{limit} tokens")
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 1), xlabel="Fraction of tasks")
    ax.invert_yaxis()
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    effect.axvline(0, color="black", linewidth=.8)
    effect.set(yticks=y, yticklabels=labels, xlim=(-1, 1),
               xlabel="Iterative minus original (paired fraction)")
    effect.invert_yaxis()
    effect.legend(fontsize=8, loc="lower right")
    ax.set_title("Static signal rates")
    effect.set_title("Paired differences; 95% task bootstrap")
    fig.suptitle(f"Exploratory static analysis: {metadata['sample_size']} held-out HumanEval tasks\n"
                 "No generated code or benchmark tests executed", fontsize=13)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/expanded"))
    parser.add_argument("--output", type=Path, default=Path("figures/expanded.png"))
    args = parser.parse_args()
    metadata, _, reports = load_verified(args.results)
    plot(metadata, reports, args.output)


if __name__ == "__main__":
    main()
