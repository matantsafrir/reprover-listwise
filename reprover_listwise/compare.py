"""Compare completed evaluation runs on exactly the same theorem list."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import summary
from .json_io import write_json


MATCHED_FIELDS = (
    "split", "manifest_sha256", "manifest_size", "timeout", "candidates_per_state",
    "device", "cpu_threads", "torch", "transformers",
)
CALL_BUDGETS = (1, 8, 16, 32, 64, 128, 192, 256, 512, 1024, 2048, 4096)


def load_run(directory):
    files = sorted(directory.glob("shard-*/config.json"))
    if not files:
        raise ValueError(f"No evaluation shards in {directory}")
    first = json.loads(files[0].read_text())
    config_fields = (*MATCHED_FIELDS, "label", "model_sha256", "shard_count", "limit")
    if first["limit"] is not None or len(files) != first["shard_count"]:
        raise ValueError(f"Expected complete evaluation shards in {directory}")
    rows = {}
    shards = set()
    for path in files:
        config = json.loads(path.read_text())
        if any(config[key] != first[key] for key in config_fields):
            raise ValueError(f"Evaluation settings differ in {path.parent}")
        shard = config["shard_index"]
        if shard in shards or not 0 <= shard < first["shard_count"]:
            raise ValueError(f"Duplicate or invalid shard in {path.parent}")
        shards.add(shard)
        positions = list(range(shard, first["manifest_size"], first["shard_count"]))
        if len(config["checkpoint_ids"]) != len(positions):
            raise ValueError(f"Unexpected theorem count in {path}")
        for index, expected_id in zip(positions, config["checkpoint_ids"]):
            result_file = path.parent / "results" / f"{index:04}.json"
            row = json.loads(result_file.read_text())
            if row["index"] != index or row["checkpoint_id"] != expected_id:
                raise ValueError(f"Unexpected theorem result in {result_file}")
            if row["outcome"] not in {"verified", "timeout", "search_exhausted"}:
                raise ValueError(f"Resolve the infrastructure error in {result_file} before comparing")
            rows[index] = row
    return first, [rows[index] for index in range(first["manifest_size"])]


def pairwise(before, after):
    pairs = list(zip(before, after, strict=True))
    solved_in_both = [(a, b) for a, b in pairs if a["outcome"] == b["outcome"] == "verified"]
    return {
        "newly_solved": sum(a["outcome"] != "verified" and b["outcome"] == "verified" for a, b in pairs),
        "no_longer_solved": sum(a["outcome"] == "verified" and b["outcome"] != "verified" for a, b in pairs),
        "solved_in_both": len(solved_in_both),
        "mean_lean_check_change_all": sum(b["lean_checks"] - a["lean_checks"] for a, b in pairs) / len(pairs),
        "mean_lean_check_change_solved_in_both": (
            sum(b["lean_checks"] - a["lean_checks"] for a, b in solved_in_both) / len(solved_in_both)
            if solved_in_both else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories in comparison order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", help="Distinct display labels for the runs")
    parser.add_argument("--compare-to-first", action="store_true",
                        help="Use the first run as the reference for every paired comparison")
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("Supply at least two evaluation runs")

    runs = [load_run(path) for path in args.runs]
    first_config, first_rows = runs[0]
    expected_ids = [row["checkpoint_id"] for row in first_rows]
    labels = args.labels if args.labels is not None else [config["label"] for config, _ in runs]
    if len(labels) != len(runs) or len(set(labels)) != len(runs):
        parser.error("Supply one distinct evaluation label per run")
    for config, rows in runs:
        if any(config[field] != first_config[field] for field in MATCHED_FIELDS):
            raise ValueError("Evaluation settings differ across models")
        if [row["checkpoint_id"] for row in rows] != expected_ids:
            raise ValueError("Different theorems were evaluated across models")

    named_runs = [(label, config, rows) for label, (config, rows) in zip(labels, runs, strict=True)]
    reference_runs = [named_runs[0]] * (len(named_runs) - 1) if args.compare_to_first else named_runs[:-1]
    comparison = {
        "protocol": {field: first_config[field] for field in MATCHED_FIELDS},
        "models": {
            label: {
                **summary(rows),
                "model_sha256": config["model_sha256"],
                "solved_by_lean_checks": {
                    budget: sum(
                        row["outcome"] == "verified" and row["lean_checks"] <= budget
                        for row in rows
                    )
                    for budget in CALL_BUDGETS
                },
            }
            for label, config, rows in named_runs
        },
        "paired_comparisons": [
            {"before": before_label, "after": after_label, **pairwise(before_rows, after_rows)}
            for (before_label, _, before_rows), (after_label, _, after_rows)
            in zip(reference_runs, named_runs[1:], strict=True)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
