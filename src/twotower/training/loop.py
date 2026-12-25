"""Two-tower training: sampled or full softmax, warmup/cosine learning rate."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import numpy as np
import torch

from twotower.data.dataset import NextItemPairs
from twotower.data.features import ItemFeatures
from twotower.data.negatives import UniformNegativeSampler
from twotower.data.splits import UnifiedSplits
from twotower.models.two_tower import TwoTowerModel
from twotower.training.logq import candidate_log_q
from twotower.training.loss import full_catalogue_softmax, in_batch_sampled_softmax
from twotower.training.seed import seed_everything


def _lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_two_tower(
    splits: UnifiedSplits,
    model_cfg,
    training_cfg,
    loss_cfg,
    *,
    seed: int,
    device: str = "cpu",
    features: ItemFeatures | None = None,
    item_init: np.ndarray | None = None,
    validate: Callable[[TwoTowerModel], dict[str, float]] | None = None,
    stop_after: int | None = None,
    log: Callable[[str], None] = print,
) -> tuple[TwoTowerModel, list[dict]]:
    """Train on ``splits.train`` and return the model and one record per epoch.

    With ``validate`` (tuning fold): after each epoch the first value it returns decides early
    stopping, and the best epoch's weights are returned. Without it (final fold): train for
    ``stop_after`` epochs on the same schedule, no held-out data involved.

    ``features`` is the item content of the fold, ``item_init`` replaces the random start of the id
    embeddings; both must come from the fit part of the same fold.
    """
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = TwoTowerModel(model_cfg, splits.vocab, features)
    if item_init is not None:
        with torch.no_grad():
            model.embedding.item_emb.weight.copy_(torch.from_numpy(item_init))
    model = model.to(device)
    pairs = NextItemPairs.from_sessions(
        splits.train,
        model_cfg.max_len,
        both_directions=training_cfg.get("both_directions", False),
        half_life_days=training_cfg.get("half_life_days"),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training_cfg.lr, weight_decay=training_cfg.weight_decay
    )
    steps_per_epoch = max(len(pairs) // training_cfg.batch_size, 1)
    total_steps = steps_per_epoch * training_cfg.epochs
    warmup = min(training_cfg.warmup_steps, total_steps // 5 + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_factor(step, warmup, total_steps)
    )
    sampler = UniformNegativeSampler(splits.vocab.n_items, seed=seed)
    full_catalogue = loss_cfg.get("full_catalogue", False)
    catalogue = torch.arange(splits.vocab.n_items, device=device)
    log_q = None
    if loss_cfg.logq_correction and not full_catalogue:
        log_q = candidate_log_q(pairs.target, splits.vocab.n_items, loss_cfg.mns_ratio).to(device)

    history: list[dict] = []
    best_score, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, (stop_after or training_cfg.epochs) + 1):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        for batch in pairs.batches(training_cfg.batch_size, rng):
            batch = {key: value.to(device) for key, value in batch.items()}
            weight = batch["weight"] if training_cfg.get("half_life_days") else None
            query = model.encode_query(batch["item_seq"], batch["mask"])
            if full_catalogue:
                loss = full_catalogue_softmax(
                    query,
                    model.encode_item(catalogue),
                    batch["item_seq"],
                    batch["target"],
                    temperature=loss_cfg.temperature,
                    weight=weight,
                )
            else:
                candidate_ids = batch["target"]
                n_uniform = round(loss_cfg.mns_ratio * len(candidate_ids))
                if n_uniform:
                    candidate_ids = torch.cat([candidate_ids, sampler.sample(n_uniform).to(device)])
                loss = in_batch_sampled_softmax(
                    query,
                    model.encode_item(candidate_ids),
                    candidate_ids,
                    batch["target"],
                    temperature=loss_cfg.temperature,
                    weight=weight,
                    log_q=log_q,
                )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach()

        record = {"epoch": epoch, "train_loss": float(epoch_loss) / steps_per_epoch}
        if validate is not None:
            record |= validate(model)
        history.append(record)
        log("  " + " ".join(f"{key}={value:.4g}" for key, value in record.items()))

        if validate is not None:
            score = list(record.values())[2]
            if score > best_score:
                best_score, best_state, bad_epochs = score, copy.deepcopy(model.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= training_cfg.early_stopping_patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), history
