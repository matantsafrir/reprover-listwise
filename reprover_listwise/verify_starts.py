"""Validate frozen source prefixes and open their initial Lean goals."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path
import tempfile

from .lean_session import LeanSession, LeanSessionError, lean_environment, write_repl_source


def load_rows(manifest: Path, workspace: Path) -> list[dict]:
    @cache
    def source_file(relative_path):
        data = (workspace.parent / relative_path).read_bytes()
        return data, hashlib.sha256(data).hexdigest()

    rows = json.loads(manifest.read_text(encoding="utf-8"))
    for row in rows:
        data, checksum = source_file(row["source"])
        prefix = row["proof_prefix"].encode("utf-8")
        if (
            checksum != row["source_sha256"]
            or prefix != data[:row["prefix_end_byte"]]
            or hashlib.sha256(prefix).hexdigest() != row["prefix_sha256"]
        ):
            raise ValueError(f"Source or prefix mismatch for {row['module']}.{row['theorem']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-workspace", type=Path, required=True)
    parser.add_argument("--repl-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    workspace = args.lean_workspace.resolve()
    rows = [row for manifest in args.manifests for row in load_rows(manifest, workspace)]
    parents = {row["parent_id"] for row in rows}
    if len(parents) != len(rows):
        raise ValueError("The manifests have overlapping or duplicate theorem parents")
    print(f"Verified {len(rows)} source prefixes against pinned Mathlib files", flush=True)
    environment = lean_environment(workspace, args.repl_dir.resolve())
    with tempfile.TemporaryDirectory(prefix="reprover-verify-") as directory:
        def validate(item):
            index, row = item
            source = Path(directory) / f"Theorem{index:04}.lean"
            try:
                write_repl_source(source, row["proof_prefix"])
                with LeanSession(workspace, environment, source) as session:
                    if not session.initial_state.pp.strip():
                        raise LeanSessionError("Empty initial Lean state")
            except (LeanSessionError, ValueError) as error:
                return f"{row['checkpoint_id']} {row['module']}.{row['theorem']}: {error}"
            finally:
                source.unlink(missing_ok=True)
            return None

        errors = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for count, error in enumerate(pool.map(validate, enumerate(rows)), 1):
                if error is not None:
                    errors.append(error)
                    print(error, flush=True)
                if count % 50 == 0:
                    print(f"Checked {count}/{len(rows)} Lean starts ({len(errors)} errors)", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)}/{len(rows)} stored theorem starts failed Lean validation")
    print(f"Opened {len(rows)} initial Lean goals", flush=True)


if __name__ == "__main__":
    main()
