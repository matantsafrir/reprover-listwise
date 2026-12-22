"""Scoring, synchronized generation, and checkpoint utilities used by listwise training."""

from pathlib import Path
import tempfile
from threading import Lock

import torch


SCORING_BATCH_SIZE = 4
INITIAL_LOGPROB_TOLERANCE = 5e-3


def candidate_scores(model, encoded, sequences):
    labels = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=-100)
    mask = labels.ne(-100)
    logits = model(
        input_ids=encoded.input_ids.expand(len(sequences), -1),
        attention_mask=encoded.attention_mask.expand(len(sequences), -1),
        decoder_input_ids=model.prepare_decoder_input_ids_from_labels(labels),
        decoder_attention_mask=mask, use_cache=False,
    ).logits.float()
    labels = labels.masked_fill(~mask, 0)
    selected_logprobs = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return selected_logprobs.masked_fill(~mask, 0).sum(dim=1)


@torch.no_grad()
def score_batches(model, encoded, sequences):
    return torch.cat([
        candidate_scores(model, encoded, sequences[i:i + SCORING_BATCH_SIZE])
        for i in range(0, len(sequences), SCORING_BATCH_SIZE)
    ])


class SharedTacticGenerator:
    """Serialize model inference and access to the shared cache."""

    def __init__(self, actor):
        self.actor = actor
        self.lock = Lock()

    def candidates(self, state):
        with self.lock:
            return self.actor.candidates(state)


def save_checkpoint(actor, output, name="checkpoint"):
    destination = output / name
    with tempfile.TemporaryDirectory(prefix="saving-", dir=output) as directory:
        staging = Path(directory) / "checkpoint"
        actor.model.save_pretrained(staging, safe_serialization=True)
        actor.tokenizer.save_pretrained(staging)
        if destination.exists():
            destination.rename(Path(directory) / "previous")
        staging.rename(destination)
    return destination
