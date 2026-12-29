"""Visualize paired static signals without running generated code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from audit import summarize


def paired_matrix(short: list[dict], long: list[dict], field: str) -> tuple[list[str], np.ndarray]:
    tables = []
    for rows in (short, long):
        groups: dict[str, dict[bool, bool]] = {}
        for row in rows:
            value = row[field]
            if not isinstance(value, bool):
                raise ValueError(f"{field} must be a boolean")
            group = groups.setdefault(row["task_id"], {})
            if row["iterative"] in group:
                raise ValueError(f"Duplicate condition for {row['task_id']}")
            group[row["iterative"]] = value
        if not groups or any(set(group) != {False, True} for group in groups.values()):
            raise ValueError("Missing paired observations")
        tables.append(groups)
    if set(tables[0]) != set(tables[1]):
        raise ValueError("Token-limit runs contain different tasks")
    tasks = sorted(tables[0], key=lambda task: int(task.rsplit("/", 1)[-1]))
    matrix = np.asarray([[table[task][condition] for table in tables for condition in (False, True)]
                         for task in tasks], dtype=int)
    return tasks, matrix


def plot_matrix(short: list[dict], long: list[dict], limits: tuple[int, int], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.2), sharey=True)
    labels = [f"{limit}\n{condition}" for limit in limits for condition in ("Original", "Iterative")]
    for ax, (field, title) in zip(axes, (
        ("syntax_valid", "Valid Python AST"),
        ("entry_point_present", "Requested name present"),
        ("ended_with_eos", "EOS token observed"),
    ), strict=True):
        tasks, matrix = paired_matrix(short, long, field)
        ax.imshow(matrix, cmap=ListedColormap(["#e7e9ed", "#438b9d"]), vmin=0, vmax=1, aspect="auto")
        for row in range(len(tasks)):
            for col in range(4):
                ax.text(col, row, "Yes" if matrix[row, col] else "No",
                        ha="center", va="center", fontsize=9,
                        color="white" if matrix[row, col] else "#333333")
        ax.set(xticks=np.arange(4), xticklabels=labels, yticks=np.arange(len(tasks)),
               yticklabels=tasks, title=title)
        ax.tick_params(length=0, labelsize=8)
    axes[0].set_ylabel("Same HumanEval problems across all conditions")
    fig.suptitle("Static signals only — not functional correctness\n"
                 "Original vs iterative instruction under two token limits", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--short-run", type=Path)
    parser.add_argument("--long-run", type=Path)
    args = parser.parse_args()
    if (args.short_run is None) != (args.long_run is None):
        parser.error("--short-run and --long-run must be provided together")
    if args.short_run is not None and args.long_run is not None:
        paths = [(run / "observations.jsonl", run / "summary.json")
                 for run in (args.short_run, args.long_run)]
    else:
        paths = [(args.results / "derived_observations.jsonl", args.results / "summary.json"),
                 (args.results / "longer_observations.jsonl", args.results / "longer_summary.json")]
    loaded = [[json.loads(line) for line in observations.read_text().splitlines()]
              for observations, _ in paths]
    short, long = loaded
    reports = [json.loads(summary.read_text()) for _, summary in paths]
    for rows, report in zip((short, long), reports, strict=True):
        if summarize(rows, report["seed"], report["max_new_tokens"]) != report:
            raise ValueError("Summary does not match observations")
    limits = tuple(report["max_new_tokens"] for report in reports)
    if len(limits) != 2 or limits[0] >= limits[1]:
        raise ValueError("Expected increasing token limits")
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_matrix(short, long, (limits[0], limits[1]), args.figures / "static_signals.png")


if __name__ == "__main__":
    main()
