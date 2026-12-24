"""In-batch sampled-softmax loss: shapes, diagonal positives, accidental-hit masking."""

import torch
import torch.nn.functional as F

from twotower.training.loss import in_batch_sampled_softmax


def _orthogonal_batch():
    # 3 queries perfectly aligned with 3 distinct items -> loss should be small
    query = torch.eye(3)
    candidate = torch.eye(3)
    ids = torch.tensor([10, 20, 30])
    return query, candidate, ids


def test_loss_is_scalar_and_low_when_aligned():
    query, candidate, ids = _orthogonal_batch()
    loss = in_batch_sampled_softmax(query, candidate, ids, ids, temperature=0.1)
    assert loss.ndim == 0
    assert loss.item() < 0.1


def test_accidental_hit_masking_changes_loss():
    # duplicate the row-0 positive into column 1 as an accidental hit
    query = torch.eye(3)
    candidate = torch.eye(3)
    target_ids = torch.tensor([10, 20, 30])
    candidate_ids = torch.tensor([10, 10, 30])  # column 1 now shares row-0's target id
    masked = in_batch_sampled_softmax(
        query, candidate, candidate_ids, target_ids, temperature=0.1, mask_accidental_hits=True
    )
    unmasked = in_batch_sampled_softmax(
        query, candidate, candidate_ids, target_ids, temperature=0.1, mask_accidental_hits=False
    )
    assert not torch.isclose(masked, unmasked)


def test_logq_correction_shifts_logits():
    query = torch.eye(2)
    candidate = torch.eye(2)
    ids = torch.tensor([1, 2])
    log_q = torch.tensor([-1e9, 0.0, -5.0])  # index 2 is a rare item -> less penalized as negative
    with_corr = in_batch_sampled_softmax(query, candidate, ids, ids, temperature=1.0, log_q=log_q)
    without = in_batch_sampled_softmax(query, candidate, ids, ids, temperature=1.0, log_q=None)
    assert not torch.isclose(with_corr, without)


def test_matches_manual_cross_entropy_without_extras():
    query, candidate, ids = _orthogonal_batch()
    loss = in_batch_sampled_softmax(
        query, candidate, ids, ids, temperature=0.5, mask_accidental_hits=False
    )
    logits = (query @ candidate.t()) / 0.5
    expected = F.cross_entropy(logits, torch.arange(3))
    assert torch.isclose(loss, expected)
