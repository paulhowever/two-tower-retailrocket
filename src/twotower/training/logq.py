"""logQ correction for in-batch sampled softmax (Yi et al., RecSys 2019).

In-batch negatives are sampled proportionally to item popularity Q(i), so popular items
are over-represented as negatives and get over-penalized. Subtracting ``log Q(i)`` from the
logit of item ``i`` corrects this sampling bias. We support an exact estimator (train
frequencies) and a streaming count-min-sketch estimator.
"""

from __future__ import annotations

import numpy as np
import torch

from twotower.data.negatives import CountMinSketch
from twotower.data.vocab import Vocab

_EPS = 1e-12


def exact_log_q(vocab: Vocab) -> torch.Tensor:
    """Exact ``log Q(i)`` per item index from train frequencies. PAD gets a very low value."""
    probs = vocab.item_probability()
    log_q = np.log(np.clip(probs, _EPS, None)).astype(np.float32)
    log_q[0] = -1e9  # PAD should never win
    return torch.from_numpy(log_q)


def sketch_log_q(vocab: Vocab, width: int = 1 << 16, depth: int = 4, seed: int = 0) -> torch.Tensor:
    """Streaming ``log Q(i)`` estimate: feed train counts through a count-min sketch."""
    sketch = CountMinSketch(width=width, depth=depth, seed=seed)
    for idx in range(1, vocab.n_items):
        sketch.update(idx, int(vocab.item_freq[idx]))
    log_q = np.full(vocab.n_items, -1e9, dtype=np.float32)
    for idx in range(1, vocab.n_items):
        log_q[idx] = np.log(max(sketch.probability(idx), _EPS))
    return torch.from_numpy(log_q)


def build_log_q(vocab: Vocab, estimator: str = "exact") -> torch.Tensor:
    if estimator == "exact":
        return exact_log_q(vocab)
    if estimator == "count_min_sketch":
        return sketch_log_q(vocab)
    raise ValueError(f"unknown logq estimator: {estimator}")
