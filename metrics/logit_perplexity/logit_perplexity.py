"""Logit Perplexity Metric."""

import numpy as np
import torch
from torch.nn import CrossEntropyLoss

import evaluate


_CITATION = """\
@article{jelinek1977perplexity,
  title={Perplexity---a measure of the difficulty of speech recognition tasks},
  author={Jelinek, Fred and Mercer, Robert L and Bahl, Lalit R and Baker, James K},
  journal={The Journal of the Acoustical Society of America},
  volume={62},
  number={S1},
  pages={S63--S63},
  year={1977},
  publisher={Acoustical Society of America}
}
"""

_DESCRIPTION = """\
Logit Perplexity computes perplexity directly from model logits and label ids,
without requiring a separate forward pass through a language model. This is
designed for use with the HuggingFace Trainer's `batch_eval_metrics=True` mode.

Perplexity for each sequence is defined as:

    PPL = exp( sum(CE_i * mask_i) / sum(mask_i) )

where CE_i is the per-token cross-entropy and mask_i indicates valid
(non-padding) positions.
"""

_KWARGS_DESCRIPTION = """\
Args:
    predictions: Logit tensor of shape `(batch, seq_len, vocab_size)`.
    references: Label tensor of shape `(batch, seq_len)` with `ignore_index`
        (default -100) at padding positions.
    ignore_index (int): Label value that marks padding tokens. Defaults to -100.
Returns:
    perplexity: mean perplexity over all sequences.
    perplexities (optional): list of per-sequence perplexity values.
Examples:
    >>> import torch, evaluate
    >>> logit_ppl = evaluate.load("logit_perplexity")
    >>> logits = torch.randn(2, 5, 100)
    >>> labels = torch.randint(0, 100, (2, 5))
    >>> logit_ppl.add_batch(predictions=logits, references=labels)
    >>> results = logit_ppl.compute()
    >>> print(sorted(results.keys()))
    ['perplexity']
"""


@evaluate.utils.file_utils.add_start_docstrings(_DESCRIPTION, _KWARGS_DESCRIPTION)
class LogitPerplexity(evaluate.Metric):
    """Perplexity computed from logits and labels using cross-entropy loss.

    Unlike the HuggingFace ``evaluate`` perplexity metric (which accepts text
    strings and runs its own model), this metric operates directly on the
    logit tensors and label ids produced by a model's forward pass.

    Overrides ``add_batch`` and ``compute`` to accumulate tensors in memory,
    bypassing Arrow serialization which cannot handle high-dimensional logit
    tensors.
    """

    def __init__(self, ignore_index: int = -100, return_individuals: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.ignore_index = ignore_index
        self._return_individuals = return_individuals
        self._loss_fct = CrossEntropyLoss(reduction="none")
        self._ppls: list[float] = []

    def _info(self):
        return evaluate.MetricInfo(
            module_type="metric",
            description=_DESCRIPTION,
            citation=_CITATION,
            inputs_description=_KWARGS_DESCRIPTION,
            features=None,
            reference_urls=[],
        )

    def _feature_names(self):
        # Override to return expected feature names since features=None
        # (we bypass Arrow serialization but CombinedEvaluations.add_batch still calls this)
        return ["predictions", "references"]

    def add_batch(self, *, predictions, references, **kwargs):
        """Accumulate per-sequence perplexity for one batch.

        Args:
            predictions: Logit tensor of shape ``(batch, seq_len, vocab_size)``.
            references:  Label tensor of shape ``(batch, seq_len)`` with
                ``ignore_index`` at padding positions.
        """
        logits = predictions
        labels = references

        if not isinstance(logits, torch.Tensor):
            logits = torch.tensor(logits)
        if not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels)

        mask = labels != self.ignore_index

        # (batch, seq_len) cross-entropy per token
        ce = self._loss_fct(logits.transpose(1, 2), labels)

        # Per-sequence mean cross-entropy, then exponentiate
        valid_counts = mask.sum(dim=1).clamp(min=1)
        mean_ce = (ce * mask).sum(dim=1) / valid_counts
        ppls = torch.exp(mean_ce)

        self._ppls.extend(ppls.tolist())

    def compute(self, *, predictions=None, references=None, **kwargs):
        """Return mean perplexity over all accumulated batches.

        If ``predictions`` and ``references`` are provided, processes them
        via ``add_batch`` first before computing.

        Returns:
            Dictionary with key ``perplexity`` (scalar mean). If
            ``return_individuals=True`` was set at construction, also includes
            ``perplexities`` (list of per-sequence values).
        """
        if predictions is not None and references is not None:
            self.add_batch(predictions=predictions, references=references, **kwargs)

        result = {
            "perplexity": float(np.mean(self._ppls)) if self._ppls else float("nan"),
        }
        if self._return_individuals:
            result["perplexities"] = list(self._ppls)
        self._ppls = []
        return result

    def _compute(self, *, predictions, references, **kwargs):
        # Required by the evaluate.Metric interface but actual logic is in
        # the overridden compute() and add_batch() methods above.
        raise NotImplementedError(
            "Use add_batch() + compute() or compute(predictions=..., references=...) instead."
        )
