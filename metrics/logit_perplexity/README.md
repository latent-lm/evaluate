---
title: Logit Perplexity
emoji: 🤗
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 3.19.1
app_file: app.py
pinned: false
tags:
- evaluate
- metric
description: >-
  Logit Perplexity computes perplexity directly from model logits and label ids,
  without requiring a separate forward pass through a language model.
---

# Metric Card for Logit Perplexity

## Metric Description

Logit Perplexity computes perplexity directly from pre-computed model logits and label ids. Unlike the standard HuggingFace `perplexity` metric (which takes raw text and runs a model forward pass internally), this metric operates on the logit tensors and label tensors that a model has already produced.

This is designed for use with the HuggingFace Trainer's `batch_eval_metrics=True` mode, where logits and labels are available in the `compute_metrics` callback.

Perplexity for each sequence is defined as:

```
PPL = exp( sum(CE_i * mask_i) / sum(mask_i) )
```

where `CE_i` is the per-token cross-entropy and `mask_i` indicates valid (non-padding) positions. Padding is identified by `label == ignore_index` (default: -100).

## Intended Uses

Evaluation of language models when logits are already available (e.g., during training or when using the HuggingFace Trainer).

## How to Use

The metric takes logit tensors and label tensors as input:

```python
import torch
import evaluate

logit_ppl = evaluate.load("logit_perplexity")
```

### Inputs

- **predictions** (Tensor): Logit tensor of shape `(batch, seq_len, vocab_size)`.
- **references** (Tensor): Label tensor of shape `(batch, seq_len)` with `ignore_index` at padding positions.
- **ignore_index** (int): Label value that marks padding tokens. Defaults to -100, matching the HuggingFace Trainer convention. Set at construction time.
- **return_individuals** (bool): Whether to include per-sequence perplexity values in the output. Defaults to False. Set at construction time.

### Output Values

A dictionary with:

- `perplexity` (float): Mean perplexity across all sequences.
- `perplexities` (list of float, optional): Per-sequence perplexity values, included when `return_individuals=True`.

```
{"perplexity": 42.5}
```

The range of this metric is [0, inf). A lower score is better.

### Examples

Using `add_batch` / `compute` (e.g., inside a Trainer `compute_metrics` callback):

```python
import torch
import evaluate

logit_ppl = evaluate.load("logit_perplexity")

# Simulate two batches of model outputs
logits_1 = torch.randn(4, 10, 50257)  # (batch, seq_len, vocab_size)
labels_1 = torch.randint(0, 50257, (4, 10))

logits_2 = torch.randn(4, 10, 50257)
labels_2 = torch.randint(0, 50257, (4, 10))

logit_ppl.add_batch(predictions=logits_1, references=labels_1)
logit_ppl.add_batch(predictions=logits_2, references=labels_2)

results = logit_ppl.compute()
print(results)
>>> {"perplexity": ...}
```

Using `compute` directly:

```python
import torch
import evaluate

logit_ppl = evaluate.load("logit_perplexity")
logits = torch.randn(4, 10, 50257)
labels = torch.randint(0, 50257, (4, 10))

results = logit_ppl.compute(predictions=logits, references=labels)
print(results["perplexity"])
```

With per-sequence values:

```python
logit_ppl = evaluate.load("logit_perplexity", return_individuals=True)
results = logit_ppl.compute(predictions=logits, references=labels)
print(results["perplexities"])  # list of per-sequence PPL values
```

## Limitations and Bias

- Perplexity scores are not comparable across models with different vocabularies or tokenizers.
- This metric assumes logits and labels are already aligned (no shifting is performed internally). If your model produces logits for next-token prediction, you should shift logits and labels before passing them in.

## Citation

```bibtex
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
```

## Further References

- [Hugging Face Perplexity Blog Post](https://huggingface.co/docs/transformers/perplexity)
- [Meister and Cotterell, "Language Model Evaluation Beyond Perplexity" (2021)](https://arxiv.org/abs/2106.00085)
