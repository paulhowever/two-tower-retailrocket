"""Sampling probabilities of the candidates, for the logQ correction (Yi et al., RecSys 2019).

A batch of ``B`` pairs offers ``B`` in-batch targets plus ``M`` uniform catalogue items as
candidates. Item ``i`` therefore appears as a candidate with probability

    Q(i) = B/(B+M) * p_target(i) + M/(B+M) * 1/n_catalogue

Using ``p_target`` alone would give a rare item drawn uniformly a far too large correction.
"""

from __future__ import annotations

import numpy as np
import torch

_EPS = 1e-12


def candidate_log_q(targets: np.ndarray, n_items: int, mns_ratio: float) -> torch.Tensor:
    """``log Q(i)`` per item index; ``n_items`` includes PAD at 0, ``mns_ratio`` is ``M / B``."""
    p_target = np.bincount(targets, minlength=n_items).astype(np.float64)
    p_target /= max(p_target.sum(), 1.0)
    uniform = np.full(n_items, 1.0 / max(n_items - 1, 1))
    q = (p_target + mns_ratio * uniform) / (1.0 + mns_ratio)
    q[0] = 0.0  # PAD is never a candidate
    return torch.from_numpy(np.log(np.clip(q, _EPS, None)).astype(np.float32))
