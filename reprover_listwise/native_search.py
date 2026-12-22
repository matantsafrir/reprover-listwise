"""ReProver's beam scoring and best-first search with a Lean-check cap.

The queue and node expansion follow lean-dojo/ReProver's proof_search.py.
The original search-node implementation is in search_tree.py (MIT).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .lean_session import LeanError, LeanSession, LeanSessionError, ProofFinished
from .search_tree import Edge, ErrorNode, InternalNode, ProofFinishedNode, Status


CANDIDATES_PER_STATE = 64
BUDGET = 192


@dataclass
class Candidate:
    tactic: str
    score: float
    token_ids: torch.Tensor


class TacticGenerator:
    def __init__(self, model_dir: Path, device: torch.device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, local_files_only=True
        ).to(device).eval()
        self.cache = {}

    @torch.no_grad()
    def candidates(self, state: str):
        if state not in self.cache:
            inputs = self.tokenizer(
                state, max_length=2048, truncation=True, return_tensors="pt"
            ).to(self.device)
            output = self.model.generate(
                **inputs, max_length=512, num_beams=CANDIDATES_PER_STATE,
                num_return_sequences=CANDIDATES_PER_STATE, length_penalty=0.0,
                early_stopping=False, do_sample=False, output_scores=True,
                return_dict_in_generate=True,
            )
            texts = self.tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
            lengths = (output.beam_indices >= 0).sum(dim=1).tolist()
            scores = output.sequences_scores.tolist()
            seen = set()
            candidates = []
            for index, text in enumerate(texts):
                tactic = text.replace("<a>", "").replace("</a>", "")
                if tactic in seen:
                    continue
                seen.add(tactic)
                candidates.append(Candidate(
                    tactic, scores[index], output.sequences[index, 1:1 + lengths[index]].clone(),
                ))
            if not candidates or any(candidate.token_ids.numel() == 0 for candidate in candidates):
                raise RuntimeError("ReProver did not produce complete candidate records")
            self.cache[state] = (inputs, candidates)
        return self.cache[state]


@dataclass
class SearchResult:
    outcome: str
    calls: int
    seconds: float
    proof: list[str]
    error: str | None = None


def continuation(session: LeanSession, actor: TacticGenerator, start: str) -> SearchResult:
    started = time.monotonic()
    calls = 1
    try:
        initial = session.run_tactic(session.initial_state, start)
        if isinstance(initial, LeanError):
            return SearchResult("first_tactic_error", calls, time.monotonic() - started, [], initial.error)
        if isinstance(initial, ProofFinished):
            return SearchResult("verified", calls, time.monotonic() - started, [start])

        root = InternalNode(initial, 0.0)
        nodes = {initial: root}
        queue = [(-root.priority, root)]
        while queue and root.status == Status.OPEN and calls < BUDGET:
            _, node = heapq.heappop(queue)
            _, candidates = actor.candidates(node.state.pp)
            edges = []
            for candidate in candidates:
                if calls == BUDGET:
                    break
                calls += 1
                result = session.run_tactic(node.state, candidate.tactic)
                child = nodes.get(result)
                if child is None:
                    if isinstance(result, ProofFinished):
                        child = ProofFinishedNode(result)
                    elif isinstance(result, LeanError):
                        child = ErrorNode(result)
                    else:
                        child = InternalNode(result, node.cumulative_logprob + candidate.score)
                        heapq.heappush(queue, (-child.priority, child))
                    nodes[result] = child
                edge = Edge(candidate.tactic, node, child)
                edges.append(edge)
                if isinstance(child, InternalNode):
                    child.in_edges.append(edge)
                if isinstance(result, ProofFinished):
                    break
            node.out_edges = edges
        if root.status == Status.PROVED:
            return SearchResult("verified", calls, time.monotonic() - started,
                                [start, *(edge.tactic for edge in root.extract_proof())])
        outcome = "check_limit" if calls == BUDGET else "search_exhausted"
        return SearchResult(outcome, calls, time.monotonic() - started, [])
    except LeanSessionError as error:
        return SearchResult("checker_error", calls, time.monotonic() - started, [], str(error))
