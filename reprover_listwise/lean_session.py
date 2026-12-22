"""LeanDojo REPL communication for saved-state tactic checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import tempfile
import time


@dataclass(frozen=True)
class TacticState:
    pp: str
    id: int = field(compare=False)


@dataclass(frozen=True)
class ProofFinished:
    tactic_state_id: int


@dataclass(frozen=True)
class LeanError:
    error: str


@dataclass(frozen=True)
class ProofGivenUp:
    pass


class LeanSessionError(RuntimeError):
    pass


class DojoTacticTimeoutError(LeanSessionError):
    pass


def lean_environment(workspace: Path, repl_dir: Path) -> dict[str, str]:
    if not (repl_dir / "Lean4Repl.olean").is_file():
        raise FileNotFoundError(f"Build Lean4Repl.olean in {repl_dir} before running the trainer")
    result = subprocess.run(
        ["lake", "env", "printenv", "LEAN_PATH"], cwd=workspace, check=True,
        capture_output=True, text=True, timeout=60,
    )
    dependencies = [
        str((workspace / path).resolve())
        for path in result.stdout.strip().split(os.pathsep) if path
    ]
    return {**os.environ, "LEAN_PATH": os.pathsep.join([str(repl_dir), *dependencies])}


def write_repl_source(path: Path, proof_prefix: str) -> None:
    if not re.search(r"\bby\s*$", proof_prefix):
        raise ValueError(f"Expected a theorem prefix ending in 'by' for {path.name}")
    module = re.search(r"(?m)^module[ \t]*$", proof_prefix)
    if module:
        offset = module.end()
        proof_prefix = proof_prefix[:offset] + "\n\nmeta import Lean4Repl" + proof_prefix[offset:]
    else:
        proof_prefix = "import Lean4Repl\n" + proof_prefix
    path.write_text(proof_prefix + "\n  lean_dojo_repl\n", encoding="utf-8")


class LeanSession:
    def __init__(self, workspace: Path, environment: dict[str, str], source: Path):
        self.workspace = workspace
        self.environment = environment
        self.source = source
        self.pending = bytearray()

    def __enter__(self):
        from contextlib import ExitStack

        self.resources = ExitStack()
        try:
            pipe_directory = Path(self.resources.enter_context(
                tempfile.TemporaryDirectory(prefix="reprover-lean-", dir=self.source.parent)
            ))
            requests, responses = pipe_directory / "requests", pipe_directory / "responses"
            os.mkfifo(requests, 0o600)
            os.mkfifo(responses, 0o600)
            self.request_fd = os.open(requests, os.O_RDWR)
            self.resources.callback(os.close, self.request_fd)
            self.response_fd = os.open(responses, os.O_RDWR | os.O_NONBLOCK)
            self.resources.callback(os.close, self.response_fd)
            self.diagnostic_path = pipe_directory / "lean.log"
            diagnostic_file = self.resources.enter_context(self.diagnostic_path.open("wb"))
            self.process = subprocess.Popen(
                ["lean", "--threads=1", "--memory=4096",
                 f"--root={self.source.parent}", str(self.source)],
                cwd=self.workspace, stdin=subprocess.DEVNULL, stdout=diagnostic_file,
                stderr=subprocess.STDOUT, env={
                    **self.environment, "VALIDATION_REPL_IN": str(requests),
                    "VALIDATION_REPL_OUT": str(responses),
                },
            )
            self.resources.callback(self._stop)
            self.reader = self.resources.enter_context(selectors.DefaultSelector())
            self.reader.register(self.response_fd, selectors.EVENT_READ)
            self.initial_state = self._read(60)
            if not isinstance(self.initial_state, TacticState):
                raise LeanSessionError(f"Expected an open initial state for {self.source.name}")
        except BaseException:
            self.resources.close()
            raise
        return self

    def __exit__(self, *_):
        self.resources.close()

    def _stop(self) -> None:
        if self.process.poll() is None:
            try:
                os.write(self.request_fd, b"exit\n")
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()

    def _read(self, timeout: int) -> TacticState | ProofFinished | LeanError:
        deadline = time.monotonic() + timeout
        while True:
            end = self.pending.find(b"\n")
            if end != -1:
                response = self.pending[:end].decode("utf-8")
                del self.pending[:end + 1]
                if not response.startswith("REPL> "):
                    raise LeanSessionError(f"Unexpected message from Lean: {response}")
                message = json.loads(response[len("REPL> "):])
                if message["error"] is not None:
                    return LeanError(message["error"])
                if message["tacticState"] == "no goals":
                    return ProofFinished(message["sid"])
                return TacticState(re.sub(r"^\d+ goals\n", "", message["tacticState"]), message["sid"])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DojoTacticTimeoutError(f"Lean did not respond in {timeout} seconds")
            if self.reader.select(min(1.0, remaining)):
                self.pending.extend(os.read(self.response_fd, 65536))
            elif self.process.poll() is not None:
                with self.diagnostic_path.open("rb") as stream:
                    stream.seek(max(0, self.diagnostic_path.stat().st_size - 2500))
                    diagnostics = stream.read().decode("utf-8", errors="replace")
                raise LeanSessionError(f"Lean exited for {self.source.name}: {diagnostics}")

    def reset(self) -> None:
        """Restore the initial proof state and discard states from the previous search."""
        os.write(self.request_fd, b"reset\n")
        state = self._read(60)
        if (
            not isinstance(state, TacticState)
            or state.id != self.initial_state.id
            or state.pp != self.initial_state.pp
        ):
            raise LeanSessionError(f"Lean failed to restore the initial state for {self.source.name}")

    def run_tactic(self, state: TacticState, tactic: str) -> TacticState | ProofFinished | LeanError:
        payload = (json.dumps({"sid": state.id, "cmd": tactic}) + "\n").encode()
        remaining = memoryview(payload)
        while remaining:
            remaining = remaining[os.write(self.request_fd, remaining):]
        return self._read(60)
