"""Evaluate a ReProver checkpoint with the native best-first search from the theorem root."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import heapq
import json
from pathlib import Path
import tempfile
import time

from .lean_session import (
    DojoTacticTimeoutError,
    LeanError,
    LeanSession,
    LeanSessionError,
    ProofFinished,
    lean_environment,
    write_repl_source,
)
from .json_io import write_json
from .search_tree import Edge, ErrorNode, InternalNode, Status
from .verify_starts import load_rows


class EvaluationSession(LeanSession):
    """Keep Lean process initialization separate from the search deadline."""

    deadline = None

    def _read(self, timeout):
        if self.deadline is not None:
            timeout = max(0.0, self.deadline - time.monotonic())
        return super()._read(timeout)


@dataclass
class Result:
    outcome: str = "search_exhausted"
    lean_checks: int = 0
    lean_errors: int = 0
    expanded_states: int = 0
    search_seconds: float = 0.0
    initialization_seconds: float = 0.0
    proof: list[str] = field(default_factory=list)
    error: str | None = None


def accepted_proof(state, tactic, parents):
    proof = [tactic]
    while state in parents:
        state, previous_tactic = parents[state]
        proof.append(previous_tactic)
    proof.reverse()
    return proof


def best_first_search(session, actor, timeout):
    """Follow ReProver's scored frontier until Lean checks a proof or time expires.

    The queue and expansion follow lean-dojo/ReProver's prover/proof_search.py
    (MIT, see the bundled licenses/LeanDojo-MIT.txt).
    """
    started = time.monotonic()
    session.deadline = started + timeout
    root = InternalNode(session.initial_state, 0.0)
    nodes = {root.state: root}
    parents = {}
    queue = [(-root.priority, root)]
    result = Result()

    try:
        while queue and root.status == Status.OPEN:
            if time.monotonic() >= session.deadline:
                result.outcome = "timeout"
                return result
            _, node = heapq.heappop(queue)
            actor.cache.clear()  # Each distinct state is expanded at most once.
            _, candidates = actor.candidates(node.state.pp)
            edges = []
            for candidate in candidates:
                if time.monotonic() >= session.deadline:
                    result.outcome = "timeout"
                    return result
                result.lean_checks += 1
                response = session.run_tactic(node.state, candidate.tactic)
                if time.monotonic() >= session.deadline:
                    result.outcome = "timeout"
                    return result
                if isinstance(response, ProofFinished):
                    result.outcome = "verified"
                    result.proof = accepted_proof(node.state, candidate.tactic, parents)
                    result.expanded_states += 1
                    return result
                if isinstance(response, LeanError):
                    child = ErrorNode(response)
                    result.lean_errors += 1
                else:
                    child = nodes.get(response)
                    if child is None:
                        child = InternalNode(response, node.cumulative_logprob + candidate.score)
                        nodes[response] = child
                        parents[response] = (node.state, candidate.tactic)
                        heapq.heappush(queue, (-child.priority, child))
                edge = Edge(candidate.tactic, node, child)
                edges.append(edge)
                if isinstance(child, InternalNode):
                    child.in_edges.append(edge)
            node.out_edges = edges
            result.expanded_states += 1
    except DojoTacticTimeoutError:
        result.outcome = "timeout"
    except LeanSessionError as error:
        result.outcome = "checker_error"
        result.error = str(error)
    finally:
        result.search_seconds = time.monotonic() - started
        actor.cache.clear()
    return result


def evaluate_theorem(row, actor, workspace, environment, source, timeout):
    started = time.monotonic()
    write_repl_source(source, row["proof_prefix"])
    try:
        with EvaluationSession(workspace, environment, source) as session:
            initialization_seconds = time.monotonic() - started
            result = best_first_search(session, actor, timeout)
            result.initialization_seconds = initialization_seconds
            return result
    except LeanSessionError as error:
        return Result(
            outcome="initialization_error",
            initialization_seconds=time.monotonic() - started,
            error=str(error),
        )


def summary(rows):
    solved = [row for row in rows if row["outcome"] == "verified"]
    return {
        "theorems": len(rows),
        "solved": len(solved),
        "solve_rate": len(solved) / len(rows),
        "outcomes": {outcome: sum(row["outcome"] == outcome for row in rows)
                     for outcome in sorted({row["outcome"] for row in rows})},
        "total_lean_checks": sum(row["lean_checks"] for row in rows),
        "mean_lean_checks": sum(row["lean_checks"] for row in rows) / len(rows),
        "mean_lean_checks_per_solved": (
            sum(row["lean_checks"] for row in solved) / len(solved) if solved else None
        ),
        "search_seconds": sum(row["search_seconds"] for row in rows),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-workspace", type=Path, required=True)
    parser.add_argument("--repl-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--expected-model-sha256", help="Check the evaluation weights")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Limit a validation smoke run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-run", type=Path)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or args.cpu_threads < 1 or not args.timeout > 0:
        parser.error("Invalid shard, thread count or search timeout")
    if args.limit is not None and (args.limit < 1 or args.split != "validation"):
        parser.error("--limit must be positive and used with validation")
    return args


def reuse_results(previous_run, subset, results_dir, config):
    """Reuse compatible theorem results after repartitioning a queued evaluation."""
    checkpoint_ids = {index: row["checkpoint_id"] for index, row in subset}
    shard_fields = {"shard_index", "shard_count", "checkpoint_ids"}
    for path in sorted(previous_run.glob("shard-*/config.json")):
        previous = json.loads(path.read_text())
        if any(previous[key] != value for key, value in config.items() if key not in shard_fields):
            raise ValueError(f"Cannot reuse results with different evaluation settings in {path}")
        for file in (path.parent / "results").glob("*.json"):
            index = int(file.stem)
            destination = results_dir / file.name
            if index not in checkpoint_ids or destination.exists():
                continue
            result = json.loads(file.read_text())
            if result["index"] != index or result["checkpoint_id"] != checkpoint_ids[index]:
                raise ValueError(f"Unexpected theorem result in {file}")
            if result["outcome"] in {"verified", "timeout", "search_exhausted"}:
                write_json(destination, result)


def main():
    args = parse_args()
    import torch
    import transformers
    from .native_search import CANDIDATES_PER_STATE, TacticGenerator

    workspace = args.lean_workspace.resolve()
    manifest = args.manifest.resolve()
    rows = load_rows(manifest, workspace)
    if any(row["split"] != args.split for row in rows):
        raise ValueError("Manifest records do not all belong to the requested split")
    if len({row["parent_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate theorem parents in the evaluator manifest")
    subset = list(enumerate(rows[:args.limit]))[args.shard_index::args.shard_count]
    if not subset:
        raise ValueError("This shard has no theorems")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this evaluation job")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    model_dir = args.model_dir.resolve()
    with (model_dir / "model.safetensors").open("rb") as stream:
        model_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.expected_model_sha256 and model_sha256 != args.expected_model_sha256:
        raise ValueError("The model weights do not match the expected checkpoint")
    config = {
        "label": args.label,
        "split": args.split,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model_dir": str(model_dir),
        "model_sha256": model_sha256,
        "timeout": args.timeout,
        "candidates_per_state": CANDIDATES_PER_STATE,
        "device": args.device,
        "cpu_threads": args.cpu_threads,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "manifest_size": len(rows),
        "limit": args.limit,
        "checkpoint_ids": [row["checkpoint_id"] for _, row in subset],
    }

    output = args.output_dir.resolve()
    results_dir = output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    config_file = output / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError("This result directory was created with different evaluation settings")
    write_json(config_file, config)
    if args.reuse_run is not None:
        reuse_results(args.reuse_run, subset, results_dir, config)

    actor = TacticGenerator(model_dir, device)
    environment = lean_environment(workspace, args.repl_dir.resolve())
    results = []
    with tempfile.TemporaryDirectory(prefix="reprover-eval-") as directory:
        source = Path(directory) / "CurrentTheorem.lean"
        for position, (index, row) in enumerate(subset, 1):
            result_file = results_dir / f"{index:04}.json"
            if result_file.exists():
                record = json.loads(result_file.read_text())
                if record["checkpoint_id"] != row["checkpoint_id"]:
                    raise ValueError(f"Unexpected theorem in {result_file}")
            else:
                print(f"Theorem {position}/{len(subset)}: {row['module']}.{row['theorem']}", flush=True)
                result = evaluate_theorem(row, actor, workspace, environment, source, args.timeout)
                record = {
                    "index": index,
                    "checkpoint_id": row["checkpoint_id"],
                    "theorem": row["theorem"],
                    "module": row["module"],
                    "area": row["area"],
                    "reference_proof_tokens": row["reference_proof_tokens"],
                    **asdict(result),
                }
                write_json(result_file, record)
                print(f"  {result.outcome}, {result.lean_checks} Lean checks, "
                      f"{result.search_seconds:.1f}s search", flush=True)
                if result.error:
                    print(f"  {result.error}", flush=True)
            results.append(record)
    totals = summary(results)
    write_json(output / "summary.json", totals)
    print(json.dumps(totals), flush=True)
    if any(row["outcome"] in {"initialization_error", "checker_error"} for row in results):
        raise SystemExit("Evaluation recorded Lean infrastructure errors. See the per-theorem results.")


if __name__ == "__main__":
    main()
