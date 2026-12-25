"""In-batch sampled-softmax cross-entropy with logQ correction and accidental-hit masking.

For a batch of ``B`` (query, positive-item) pairs, the candidate set is the ``B`` positives
plus ``M`` Mixed-Negative-Sampling (MNS) uniform catalog negatives. Row ``i``'s positive is
candidate column ``i``. We correct logits by ``-log Q(item)`` and mask any *other* candidate
column that happens to hold the same item id as row ``i``'s target (accidental hits).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_NEG_INF = float("-inf")


def _weighted_cross_entropy(logits, labels, weight) -> torch.Tensor:
    if weight is None:
        return F.cross_entropy(logits, labels)
    return (weight * F.cross_entropy(logits, labels, reduction="none")).mean()


def in_batch_sampled_softmax(
    query_emb: torch.Tensor,  # [B, d], L2-normalized
    candidate_emb: torch.Tensor,  # [C, d], L2-normalized (C = B + M)
    candidate_ids: torch.Tensor,  # [C] item indices of each candidate column
    target_ids: torch.Tensor,  # [B] item index of each row's positive (== candidate_ids[:B])
    temperature: float,
    log_q: torch.Tensor | None = None,  # [n_items] or None to disable the correction
    mask_accidental_hits: bool = True,
    weight: torch.Tensor | None = None,  # [B], default: every pair counts the same
) -> torch.Tensor:
    """Return the mean sampled-softmax cross-entropy loss over the batch."""
    b = query_emb.size(0)
    logits = (query_emb @ candidate_emb.t()) / temperature  # [B, C]

    if log_q is not None:
        logits = logits - log_q[candidate_ids].unsqueeze(0)  # subtract log Q per candidate column

    if mask_accidental_hits:
        # column j is an accidental hit for row i if candidate_ids[j] == target_ids[i] and j != i
        same = candidate_ids.unsqueeze(0) == target_ids.unsqueeze(1)  # [B, C]
        diag = torch.zeros_like(same)
        diag[torch.arange(b), torch.arange(b)] = True
        accidental = same & ~diag
        logits = logits.masked_fill(accidental, _NEG_INF)

    labels = torch.arange(b, device=query_emb.device)
    return _weighted_cross_entropy(logits, labels, weight)


def full_catalogue_softmax(
    query_emb: torch.Tensor,  # [B, d]
    item_emb: torch.Tensor,  # [n_items, d], row 0 is PAD
    context: torch.Tensor,  # [B, L] item indices of the context, 0 where padded
    target_ids: torch.Tensor,  # [B]
    temperature: float,
    weight: torch.Tensor | None = None,  # [B]
) -> torch.Tensor:
    """Cross-entropy over every catalogue item that is not in the context.

    Items of the context are never recommended, so they are not negatives either. The PAD column is
    removed by the padding of the context or, for contexts without padding, explicitly.
    """
    logits = (query_emb @ item_emb.t()) / temperature
    excluded = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, context, True)
    excluded[:, 0] = True
    return _weighted_cross_entropy(logits.masked_fill(excluded, _NEG_INF), target_ids, weight)
