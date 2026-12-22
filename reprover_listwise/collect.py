"""Label all frozen ReProver first tactics with independent Lean searches."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

from .lean_session import LeanSession, LeanSessionError, lean_environment, write_repl_source
from .native_search import BUDGET, CANDIDATES_PER_STATE, TacticGenerator, continuation
from .common import SharedTacticGenerator
from .json_io import write_json
from .verify_starts import load_rows

import torch
import transformers


def softmax(scores):
    largest = max(scores)
    weights = [math.exp(score - largest) for score in scores]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def make_targets(scores, verified):
    good = [index for index, success in enumerate(verified) if success]
    if not good:
        return None
    proportional_weights = softmax([scores[index] for index in good])
    uniform = [0.0] * len(scores)
    proportional = [0.0] * len(scores)
    for index, probability in zip(good, proportional_weights, strict=True):
        uniform[index] = 1.0 / len(good)
        proportional[index] = probability
    return {"uniform": uniform, "proportional": proportional}


def label_rank_batch(ranks, candidates, workspace, environment, source, root, generator):
    results = []
    session_starts = 0
    with ExitStack() as sessions:
        def open_session():
            nonlocal session_starts
            session = sessions.enter_context(LeanSession(workspace, environment, source))
            session_starts += 1
            if session.initial_state.pp != root:
                raise LeanSessionError(f"Worker opened a different starting goal in {source.name}")
            return session

        session = open_session()
        for position, rank in enumerate(ranks):
            if position:
                try:
                    session.reset()
                except LeanSessionError:
                    sessions.close()
                    session = open_session()

            result = continuation(session, generator, candidates[rank].tactic)
            retry_checks = 0
            if result.outcome == "checker_error":
                retry_checks = result.calls
                sessions.close()
                session = open_session()
                result = continuation(session, generator, candidates[rank].tactic)
            if result.outcome == "checker_error":
                raise LeanSessionError(f"Rank {rank + 1} failed after a fresh session retry: {result.error}")
            results.append((rank, result, retry_checks))
    return results, session_starts


def collect_theorem(row, index, actor, workspace, environment, source, workers):
    started = time.monotonic()
    actor.cache.clear()
    write_repl_source(source, row["proof_prefix"])
    with LeanSession(workspace, environment, source) as session:
        root = session.initial_state.pp
    _, candidates = actor.candidates(root)
    scores = [candidate.score for candidate in candidates]
    if not scores or not all(math.isfinite(score) for score in scores):
        raise ValueError(f"Invalid candidate scores for {row['theorem']}")
    records = [
        {
            "rank": index + 1,
            "tactic": candidate.tactic,
            "token_ids": candidate.token_ids.tolist(),
            "score": candidate.score,
        }
        for index, candidate in enumerate(candidates)
    ]

    worker_count = min(workers, len(candidates))
    generator = SharedTacticGenerator(actor)
    session_starts = 1
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        batches = [
            pool.submit(
                label_rank_batch, range(worker, len(candidates), worker_count),
                candidates, workspace, environment, source, root, generator,
            )
            for worker in range(worker_count)
        ]
        for batch in batches:
            results, starts = batch.result()
            session_starts += starts
            for rank, search, retry_checks in results:
                records[rank]["search"] = asdict(search)
                records[rank]["retry_checks"] = retry_checks
    actor.cache.clear()

    verified = [record["search"]["outcome"] == "verified" for record in records]
    checks = sum(record["search"]["calls"] + record["retry_checks"] for record in records)
    return {
        "index": index,
        "checkpoint_id": row["checkpoint_id"],
        "parent_id": row["parent_id"],
        "module": row["module"],
        "theorem": row["theorem"],
        "area": row["area"],
        "state": root,
        "candidates": records,
        "reference_probabilities": softmax(scores),
        "targets": make_targets(scores, verified),
        "verified_candidates": sum(verified),
        "collection_lean_checks": checks,
        "lean_sessions_opened": session_starts,
        "elapsed_seconds": time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-workspace", type=Path, required=True)
    parser.add_argument("--repl-dir", type=Path, required=True)
    parser.add_argument("--repair-repl-dir", type=Path, help="Retry recorded checker errors with a repaired REPL")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--expected-model-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-theorems", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or min(args.workers, args.cpu_threads) < 1:
        parser.error("Invalid shard or worker setting")

    workspace = args.lean_workspace.resolve()
    manifest = args.manifest.resolve()
    rows = load_rows(manifest, workspace)
    if len(rows) != args.expected_theorems or any(row["split"] != "train" for row in rows):
        raise ValueError(f"Expected a frozen manifest of {args.expected_theorems} training theorems")
    subset = list(enumerate(rows))[args.shard_index::args.shard_count]
    if not subset:
        raise ValueError("This shard has no assigned theorems")
    model_dir = args.model_dir.resolve()
    with (model_dir / "model.safetensors").open("rb") as stream:
        model_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if model_sha256 != args.expected_model_sha256:
        raise ValueError("The model weights differ from the pinned original ReProver checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the collector")

    output = args.output_dir.resolve()
    results_dir = output / "results"
    errors_dir = output / "errors"
    results_dir.mkdir(parents=True, exist_ok=True)
    errors_dir.mkdir(exist_ok=True)
    repl_dir = args.repl_dir.resolve()
    config = {
        "split": "train",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model_sha256": model_sha256,
        "model_dir": str(model_dir),
        "repl_sha256": hashlib.sha256((repl_dir / "Lean4Repl.olean").read_bytes()).hexdigest(),
        "candidates_per_state": CANDIDATES_PER_STATE,
        "checks_per_attempt": BUDGET,
        "workers": args.workers,
        "cpu_threads": args.cpu_threads,
        "device": "cuda",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "checkpoint_ids": [row["checkpoint_id"] for _, row in subset],
    }
    config_path = output / "config.json"
    if args.repair_repl_dir is not None and not config_path.is_file():
        raise ValueError("A checker repair requires the existing shard configuration")
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("The shard already has results with different settings")
    write_json(config_path, config)

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    actor = TacticGenerator(model_dir, torch.device("cuda"))
    active_repl_dir = args.repair_repl_dir.resolve() if args.repair_repl_dir is not None else repl_dir
    environment = lean_environment(workspace, active_repl_dir)
    repair_sha256 = None
    if args.repair_repl_dir is not None:
        repair_sha256 = hashlib.sha256((active_repl_dir / "Lean4Repl.olean").read_bytes()).hexdigest()
    completed = []
    failures = 0
    with tempfile.TemporaryDirectory(prefix="reprover-listwise-") as directory:
        source = Path(directory) / "CurrentTheorem.lean"
        for position, (index, row) in enumerate(subset, 1):
            result_path = results_dir / f"{index:04}.json"
            error_path = errors_dir / f"{index:04}.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if result["checkpoint_id"] != row["checkpoint_id"] or result["index"] != index:
                    raise ValueError(f"Unexpected theorem in {result_path}")
            else:
                previous_error = None
                if repair_sha256 is not None:
                    error = json.loads(error_path.read_text())
                    if error["checkpoint_id"] != row["checkpoint_id"]:
                        raise ValueError(f"Unexpected theorem in {error_path}")
                    previous_error = error["error"]
                print(f"Theorem {position}/{len(subset)}: {row['module']}.{row['theorem']}", flush=True)
                try:
                    result = collect_theorem(row, index, actor, workspace, environment, source, args.workers)
                except LeanSessionError as error:
                    failures += 1
                    write_json(error_path, {"checkpoint_id": row["checkpoint_id"], "error": str(error)})
                    print(f"  Lean checker error: {error}", flush=True)
                    continue
                if repair_sha256 is not None:
                    result["checker_repair"] = {"repl_sha256": repair_sha256, "previous_error": previous_error}
                write_json(result_path, result)
                print(
                    f"  {len(result['candidates'])} attempts, {result['verified_candidates']} verified, "
                    f"{result['collection_lean_checks']} checks, {result['lean_sessions_opened']} Lean sessions, "
                    f"{result['elapsed_seconds']:.1f}s",
                    flush=True,
                )
            error_path.unlink(missing_ok=True)
            completed.append(result)

    summary = {
        "status": "completed" if not failures else "incomplete",
        "assigned_theorems": len(subset),
        "completed_theorems": len(completed),
        "checker_error_theorems": failures,
        "theorems_with_targets": sum(row["targets"] is not None for row in completed),
        "theorems_with_mixed_outcomes": sum(
            0 < row["verified_candidates"] < len(row["candidates"]) for row in completed
        ),
        "labeled_tactics": sum(len(row["candidates"]) for row in completed),
        "verified_tactics": sum(row["verified_candidates"] for row in completed),
        "lean_checks": sum(row["collection_lean_checks"] for row in completed),
        "seconds_spent_on_completed_theorems": sum(row["elapsed_seconds"] for row in completed),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(f"Retry {failures} theorems with checker errors; completed rows are saved in {results_dir}")


if __name__ == "__main__":
    main()
