"""Run the collection, training, evaluation, and comparison recipes from the report."""

import argparse
import fcntl
import json
import subprocess
import sys

from .settings import DATA, LEAN, MODEL, MODEL_SHA256, ROOT, WORK


COLLECTIONS = {"initial": (100, 2), "remaining": (500, 2), "extension": (1500, 4)}
EVALUATION_SHARDS = 2


def execute(module, arguments, lock=None):
    command = [sys.executable, "-u", "-m", f"reprover_listwise.{module}", *map(str, arguments)]
    if lock is None:
        subprocess.run(command, cwd=ROOT, check=True)
        return
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another process is already writing {lock.stem}") from None
        subprocess.run(command, cwd=ROOT, check=True)


def collect(name, shard, repair):
    size, shards = COLLECTIONS[name]
    output = WORK / "labels" / name / f"shard-{shard}"
    arguments = [
        "--lean-workspace", LEAN, "--repl-dir", WORK / "repl/collection",
        "--model-dir", MODEL, "--expected-model-sha256", MODEL_SHA256,
        "--manifest", WORK / "manifests" / f"{name}.json", "--expected-theorems", size,
        "--shard-index", shard, "--shard-count", shards, "--workers", 6, "--cpu-threads", 2,
        "--output-dir", output,
    ]
    if repair:
        arguments += ["--repair-repl-dir", WORK / "repl/repair"]
    execute("collect", arguments, output / ".lock")


def train(name, config):
    manifests = WORK / "manifests"
    labels = WORK / "labels"
    output = WORK / "training" / name
    arguments = [
        "--target", config["target"], "--learning-rate", config["learning_rate"],
        "--epochs", config["epochs"], "--cpu-threads", 4,
        "--model-dir", MODEL, "--expected-model-sha256", MODEL_SHA256,
        "--manifest", manifests / "train.json",
        "--initial-manifest", manifests / "initial.json", "--initial-collection", labels / "initial",
        "--remaining-manifest", manifests / "remaining.json", "--remaining-collection", labels / "remaining",
        "--output-dir", output,
    ]
    if config["theorems"] == 2100:
        arguments += [
            "--extension-manifest", manifests / "extension.json", "--extension-collection", labels / "extension",
        ]
    execute("train", arguments, output.with_suffix(".lock"))
    summary = json.loads((output / "summary.json").read_text())
    if summary["optimizer_updates"] != config["updates"]:
        raise ValueError(f"Expected {config['updates']} optimizer updates in {name}")


def evaluate(split, name, shard):
    model_dir = MODEL
    if name != "baseline":
        training = WORK / "training" / name
        summary = json.loads((training / "summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError(f"Training is incomplete in {training}")
        model_dir = training / "checkpoint"

    output = WORK / "evaluation" / split / name / f"shard-{shard}"
    arguments = [
        "--lean-workspace", LEAN, "--repl-dir", WORK / "repl/evaluation",
        "--manifest", WORK / "manifests" / f"{split}.json", "--split", split,
        "--model-dir", model_dir, "--label", name, "--device", "cuda", "--cpu-threads", 6,
        "--timeout", 600, "--shard-index", shard, "--shard-count", EVALUATION_SHARDS,
        "--output-dir", output,
    ]
    if name == "baseline":
        arguments += ["--expected-model-sha256", MODEL_SHA256]
    execute("evaluate", arguments, output / ".lock")


def main():
    experiments = json.loads((DATA / "experiments.json").read_text())
    configs = experiments["models"]
    splits = {"validation": ["baseline", *configs], "test": ["baseline", *experiments["test_models"]]}

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect")
    collector.add_argument("collection", choices=COLLECTIONS)
    collector.add_argument("shard", type=int)
    collector.add_argument("--repair", action="store_true", help="Retry only recorded checker errors")
    trainer = commands.add_parser("train")
    trainer.add_argument("model", choices=configs)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("split", choices=splits)
    evaluator.add_argument("model", choices=("baseline", *configs))
    evaluator.add_argument("shard", type=int, choices=range(EVALUATION_SHARDS))
    comparison = commands.add_parser("compare")
    comparison.add_argument("split", choices=splits)
    commands.add_parser("list-models")
    args = parser.parse_args()

    if args.command == "collect":
        if not 0 <= args.shard < COLLECTIONS[args.collection][1]:
            collector.error(f"Invalid shard for the {args.collection} collection")
        collect(args.collection, args.shard, args.repair)
    elif args.command == "train":
        train(args.model, configs[args.model])
    elif args.command == "evaluate":
        if args.model not in splits[args.split]:
            evaluator.error(f"{args.model} was not selected for {args.split} evaluation")
        evaluate(args.split, args.model, args.shard)
    elif args.command == "compare":
        directory = WORK / "evaluation" / args.split
        execute("compare", [
            *(directory / name for name in splits[args.split]),
            "--compare-to-first", "--output", directory / "comparison.json",
        ])
    else:
        print("\n".join(configs))


if __name__ == "__main__":
    main()
