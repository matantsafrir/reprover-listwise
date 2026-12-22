"""Prepare the checked-out Lean sources, frozen theorem manifests, and ReProver checkpoint."""

import argparse
from functools import cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from .settings import DATA, LEAN, MODEL, MODEL_REPO, MODEL_REVISION, MODEL_SHA256, ROOT, WORK


def materialize_manifests():
    """Recover the exact manifest bytes from pinned source files and frozen row metadata."""
    frozen = json.loads((DATA / "manifests.json").read_text(encoding="utf-8"))

    @cache
    def read_source(path, expected_hash):
        content = (ROOT / path).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise ValueError(f"Mathlib source checksum mismatch in {path}")
        return content

    manifests = {}
    for name, rows in frozen["splits"].items():
        manifests[name] = []
        for row in rows:
            source = read_source(row["source"], row["source_sha256"])
            prefix = source[:row["prefix_end_byte"]]
            if hashlib.sha256(prefix).hexdigest() != row["prefix_sha256"]:
                raise ValueError(f"Proof source prefix mismatch for {row['checkpoint_id']}")
            # Preserve the original manifest's field order and serialization.
            row = dict(row)
            band = row.pop("reference_length_band")
            row["proof_prefix"] = prefix.decode("utf-8")
            row["reference_length_band"] = band
            manifests[name].append(row)

    train = {row["checkpoint_id"]: row for row in manifests["train"]}
    initial = frozen["initial_collection"]
    manifests["initial"] = [dict(train[key], reference_length_band=band) for key, band in initial.items()]
    manifests["remaining"] = [row for key, row in train.items() if key not in initial]
    output = WORK / "manifests"
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in manifests.items():
        content = (json.dumps(rows, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if hashlib.sha256(content).hexdigest() != frozen["manifest_sha256"][name]:
            raise ValueError(f"Reconstructed manifest does not match the frozen {name} split")
        (output / f"{name}.json").write_bytes(content)
        print(f"{name}: verified {len(rows)} theorems", flush=True)


def build_checkers():
    # Native evaluation uses the original checker. Collection reuses a session
    # by resetting it, and retries recorded infrastructure errors with the repair.
    with tempfile.TemporaryDirectory(prefix="reprover-checker-") as directory:
        source = Path(directory) / "Lean4Repl.lean"
        shutil.copyfile(LEAN / source.name, source)
        for variant, patch_name in (
            ("evaluation", None),
            ("collection", "collector-reset.patch"),
            ("repair", "collector-repair.patch"),
        ):
            if patch_name is not None:
                with (LEAN / patch_name).open("rb") as patch:
                    subprocess.run(["patch", "--silent", str(source)], stdin=patch, check=True)
            output = WORK / "repl" / variant
            output.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["lake", "env", "lean", f"--root={directory}", "-o",
                 str(output / "Lean4Repl.olean"), str(source)],
                cwd=LEAN,
                check=True,
            )


def download_model():
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=MODEL,
        allow_patterns=["*.json", "*.safetensors", "*.model"],
    )
    with (MODEL / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError("Downloaded weights do not match the pinned ReProver checkpoint")
    print(f"Verified ReProver weights in {MODEL.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("lean", "model"))
    parser.add_argument("--skip-cache", action="store_true", help="Use an existing Mathlib build cache")
    args = parser.parse_args()
    if args.component == "model":
        if args.skip_cache:
            parser.error("--skip-cache applies to Lean preparation")
        download_model()
        return

    modules = (DATA / "imports.txt").read_text().splitlines()
    if not args.skip_cache:
        subprocess.run(["lake", "exe", "cache", "get", *modules], cwd=LEAN, check=True)
    pinned = next(package["rev"] for package in json.loads(
        (LEAN / "lake-manifest.json").read_text()
    )["packages"] if package["name"] == "mathlib")
    revision = subprocess.check_output(
        ["git", "-C", str(LEAN / ".lake/packages/mathlib"), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != pinned:
        raise ValueError(f"Expected Mathlib {pinned}, found {revision}")
    materialize_manifests()
    build_checkers()


if __name__ == "__main__":
    main()
