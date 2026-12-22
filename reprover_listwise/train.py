"""Train ReProver to match a target distribution over saved first tactics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import transformers

from .native_search import BUDGET, CANDIDATES_PER_STATE, TacticGenerator
from .common import (
    INITIAL_LOGPROB_TOLERANCE,
    SCORING_BATCH_SIZE,
    candidate_scores,
    save_checkpoint,
    score_batches,
)
from .json_io import write_json


TARGETS = ("uniform", "proportional")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_collection(manifest, directory, model_hash, shard_count=2):
    rows = read_json(manifest)
    manifest_hash = digest(manifest)
    records = []
    for shard_index in range(shard_count):
        shard = directory / f"shard-{shard_index}"
        config = read_json(shard / "config.json")
        summary = read_json(shard / "summary.json")
        positions = range(shard_index, len(rows), shard_count)
        expected_config = {
            "split": "train",
            "manifest_sha256": manifest_hash,
            "model_sha256": model_hash,
            "candidates_per_state": CANDIDATES_PER_STATE,
            "checks_per_attempt": BUDGET,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "checkpoint_ids": [rows[index]["checkpoint_id"] for index in positions],
        }
        if any(config[key] != value for key, value in expected_config.items()):
            raise ValueError(f"Unexpected collection settings in {shard}")
        if summary["status"] != "completed" or summary["completed_theorems"] != len(positions):
            raise ValueError(f"Incomplete collection shard: {shard}")
        for index in positions:
            path = shard / "results" / f"{index:04}.json"
            record = read_json(path)
            if any(record[key] != rows[index][key] for key in ("checkpoint_id", "parent_id", "theorem")):
                raise ValueError(f"Unexpected theorem in {path}")
            if record["index"] != index:
                raise ValueError(f"Unexpected theorem index in {path}")
            check_targets(record, path)
            records.append(record)
    return records


def check_targets(record, path):
    candidates = record["candidates"]
    if not 1 <= len(candidates) <= CANDIDATES_PER_STATE:
        raise ValueError(f"Unexpected candidate count in {path}")
    verified = [candidate["search"]["outcome"] == "verified" for candidate in candidates]
    if record["verified_candidates"] != sum(verified):
        raise ValueError(f"Unexpected verified candidate count in {path}")
    targets = record["targets"]
    if not any(verified):
        if targets is not None:
            raise ValueError(f"Found a target without a verified tactic in {path}")
        return
    if targets is None:
        raise ValueError(f"Missing targets in {path}")
    for name in TARGETS:
        weights = targets[name]
        if (
            len(weights) != len(candidates)
            or not math.isclose(math.fsum(weights), 1.0, abs_tol=1e-9)
            or any(weight < 0 or (weight and not success)
                   for weight, success in zip(weights, verified, strict=True))
        ):
            raise ValueError(f"Invalid {name} target in {path}")


def training_groups(rows, records):
    parents = {row["parent_id"] for row in rows}
    checkpoints = {row["checkpoint_id"] for row in rows}
    if not len(rows) == len(parents) == len(checkpoints):
        raise ValueError("Training manifests contain duplicate theorems")
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Expected training-only manifests")
    by_checkpoint = {record["checkpoint_id"]: record for record in records}
    if len(records) != len(rows) or by_checkpoint.keys() != checkpoints:
        raise ValueError("The collections must exactly cover the training manifests")
    if any(by_checkpoint[row["checkpoint_id"]]["parent_id"] != row["parent_id"] for row in rows):
        raise ValueError("A collected theorem parent differs from its training manifest")
    groups = [by_checkpoint[row["checkpoint_id"]] for row in rows
              if by_checkpoint[row["checkpoint_id"]]["targets"] is not None]
    if not groups:
        raise ValueError("No collected groups have verified tactics")
    return groups


def update(actor, optimizer, group, target_name, check_reference=False):
    candidates = group["candidates"]
    encoded = actor.tokenizer(
        group["state"], max_length=2048, truncation=True, return_tensors="pt"
    ).to(actor.device)
    sequences = [torch.tensor(candidate["token_ids"], dtype=torch.long, device=actor.device)
                 for candidate in candidates]
    target = torch.tensor(group["targets"][target_name], dtype=torch.float32, device=actor.device)
    scores = score_batches(actor.model, encoded, sequences).float()
    log_probs = scores.log_softmax(0)
    if check_reference:
        reference = scores.new_tensor([candidate["score"] for candidate in candidates]).log_softmax(0)
        error = (log_probs - reference).abs().max().item()
        if error > INITIAL_LOGPROB_TOLERANCE:
            raise RuntimeError(f"Initial tactic log probabilities differ from the recorded scores by {error:.6g}")
        print(f"Initial recorded-score check passed (maximum log probability error {error:.3g})", flush=True)
    loss = -(target * log_probs).sum()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite listwise loss on {group['theorem']}")

    # Differentiate the whole list, then recompute the scoring graph in small batches.
    probabilities = log_probs.exp()
    score_gradient = probabilities * target.sum() - target
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(sequences), SCORING_BATCH_SIZE):
        portion = slice(start, start + SCORING_BATCH_SIZE)
        candidate_scores(actor.model, encoded, sequences[portion]).backward(score_gradient[portion])
    grad_norm = torch.nn.utils.clip_grad_norm_(actor.model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    verified = torch.tensor([candidate["search"]["outcome"] == "verified" for candidate in candidates],
                            device=actor.device)
    return {
        "loss": loss.item(),
        "gradient_norm_before_clipping": grad_norm.item(),
        "probability_mass_on_verified_tactics": probabilities[verified].sum().item(),
        "top_tactic_verified": bool(verified[scores.argmax()].item()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--expected-model-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initial-manifest", type=Path, required=True)
    parser.add_argument("--remaining-manifest", type=Path, required=True)
    parser.add_argument("--initial-collection", type=Path, required=True)
    parser.add_argument("--remaining-collection", type=Path, required=True)
    parser.add_argument("--extension-manifest", type=Path)
    parser.add_argument("--extension-collection", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if (args.extension_manifest is None) != (args.extension_collection is None):
        parser.error("Supply both the extension manifest and collection")
    if args.cpu_threads < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate and thread count must be positive")
    if args.epochs < 1:
        parser.error("Epoch count must be positive")

    started = time.monotonic()
    model_dir = args.model_dir.resolve()
    model_hash = digest(model_dir / "model.safetensors")
    if model_hash != args.expected_model_sha256:
        raise ValueError("Expected the original ReProver weights")
    initial = load_collection(args.initial_manifest, args.initial_collection, model_hash)
    remaining = load_collection(args.remaining_manifest, args.remaining_collection, model_hash)
    if (len(initial), len(remaining)) != (100, 500):
        raise ValueError("Expected the completed collections of 100 and 500 theorems")
    rows = read_json(args.manifest)
    if len(rows) != 600:
        raise ValueError("Expected the original 600-theorem manifest")
    records = initial + remaining
    collections = [args.initial_collection, args.remaining_collection]
    if args.extension_manifest is not None:
        extension = load_collection(args.extension_manifest, args.extension_collection, model_hash, shard_count=4)
        if len(extension) != 1500:
            raise ValueError("Expected the completed collection of 1,500 additional theorems")
        records.extend(extension)
        rows.extend(read_json(args.extension_manifest))
        collections.append(args.extension_collection)
    groups = training_groups(rows, records)
    labeled_groups = len(rows)
    print(f"Validated all {labeled_groups} labeled groups. Training on {len(groups)} with verified tactics.",
          flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for listwise training")

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    config = {
        "target": args.target,
        "split": "train",
        "manifest_sha256": digest(args.manifest),
        "model_dir": str(model_dir),
        "starting_model_sha256": model_hash,
        "collections": [str(directory.resolve()) for directory in collections],
        "labeled_groups": labeled_groups,
        "checkpoint_ids": [group["checkpoint_id"] for group in groups],
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": 0.0,
        "epochs": args.epochs,
        "gradient_clip_norm": 1.0,
        "cpu_threads": args.cpu_threads,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    if args.extension_manifest is not None:
        config["extension_manifest_sha256"] = digest(args.extension_manifest)
    write_json(output / "config.json", config)

    # Keep dropout disabled to score the same model in both gradient passes.
    actor = TacticGenerator(model_dir, torch.device("cuda"))
    optimizer = torch.optim.AdamW(actor.model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    losses = []
    epoch_results = []
    updates_per_epoch = len(groups)
    total_updates = args.epochs * updates_per_epoch
    with (output / "groups.jsonl").open("w", encoding="utf-8") as trace:
        for epoch in range(1, args.epochs + 1):
            print(f"Epoch {epoch}/{args.epochs}", flush=True)
            first_step = (epoch - 1) * updates_per_epoch + 1
            for step, group in enumerate(groups, first_step):
                stats = update(actor, optimizer, group, args.target, check_reference=step == 1)
                losses.append(stats["loss"])
                row = {
                    "epoch": epoch,
                    "step": step,
                    "checkpoint_id": group["checkpoint_id"],
                    "theorem": group["theorem"],
                    "candidates": len(group["candidates"]),
                    "verified_candidates": group["verified_candidates"],
                    **stats,
                }
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")
                trace.flush()
                print(
                    f"Step {step}/{total_updates}  {group['theorem']}  loss {stats['loss']:.4f}  "
                    f"verified mass {stats['probability_mass_on_verified_tactics']:.3f}",
                    flush=True,
                )

            checkpoint_name = "checkpoint" if epoch == args.epochs else f"checkpoint-epoch-{epoch}"
            checkpoint = save_checkpoint(actor, output, checkpoint_name)
            mean_loss = math.fsum(losses[-updates_per_epoch:]) / updates_per_epoch
            epoch_results.append({
                "epoch": epoch,
                "mean_training_loss": mean_loss,
                "checkpoint": str(checkpoint),
            })
            print(f"Epoch {epoch} mean loss {mean_loss:.4f}. Saved {checkpoint}", flush=True)

    summary = {
        "status": "completed",
        "target": args.target,
        "labeled_groups": labeled_groups,
        "groups_without_targets": labeled_groups - len(groups),
        "groups": len(groups),
        "optimizer_updates": len(losses),
        "epochs": args.epochs,
        "epoch_results": epoch_results,
        "mean_training_loss": math.fsum(losses) / len(losses),
        "checkpoint": str(checkpoint),
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
