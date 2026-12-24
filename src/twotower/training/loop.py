"""Two-tower training loop: sampled softmax + logQ + MNS, warmup/cosine, val early stopping."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader

from twotower.data.dataset import SessionDataset, collate_sessions
from twotower.data.negatives import UniformNegativeSampler
from twotower.data.splits import UnifiedSplits
from twotower.eval.metrics import ndcg_at_k, recall_at_k
from twotower.index.build import build_item_index
from twotower.index.retrieve import retrieve
from twotower.models.two_tower import TwoTowerModel
from twotower.training.logq import build_log_q
from twotower.training.loss import in_batch_sampled_softmax

_VAL_MONITOR_CAP = 5000  # cap val sessions used for the per-epoch quality monitor (speed)


@dataclass
class TrainHistory:
    val_recall: list[float] = field(default_factory=list)
    val_ndcg: list[float] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)


def _cosine_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def _validate(model, splits, cfg, device, k_recall, k_ndcg) -> tuple[float, float]:
    val = splits.val.head(_VAL_MONITOR_CAP)
    if len(val) == 0:
        return 0.0, 0.0
    index, _ = build_item_index(model, splits.vocab, factory="Flat", device=device)
    out = retrieve(model, val, index, k=k_recall, model_name="val", device=device)
    recall = float(recall_at_k(out.recommended, out.ground_truth, k_recall).mean())
    ndcg = float(ndcg_at_k(out.recommended, out.ground_truth, k_ndcg).mean())
    return recall, ndcg


def train_two_tower(
    splits: UnifiedSplits,
    model_cfg,
    training_cfg,
    loss_cfg,
    eval_cfg,
    device: str = "cpu",
    logger=None,
) -> tuple[TwoTowerModel, TrainHistory]:
    """Train a two-tower model and return the best-on-validation checkpoint + history."""
    vocab = splits.vocab
    model = TwoTowerModel(model_cfg, vocab.n_items, vocab.n_categories, loss_cfg.temperature).to(
        device
    )

    dataset = SessionDataset(splits.train, mode="train", max_len=model_cfg.get("max_len", 50))
    loader = DataLoader(
        dataset,
        batch_size=training_cfg.batch_size,
        shuffle=True,
        num_workers=training_cfg.get("num_workers", 0),
        collate_fn=collate_sessions,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training_cfg.lr, weight_decay=training_cfg.weight_decay
    )
    total_steps = max(len(loader) * training_cfg.epochs, 1)
    scheduler = _cosine_warmup(optimizer, training_cfg.get("warmup_steps", 0), total_steps)

    log_q = (
        build_log_q(vocab, loss_cfg.logq_estimator).to(device) if loss_cfg.logq_correction else None
    )
    neg_sampler = UniformNegativeSampler(vocab.n_items, seed=0)
    cats = torch.from_numpy(vocab.idx2category).long().to(device)
    use_amp = training_cfg.get("amp", False) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    k_recall, k_ndcg = eval_cfg.primary_k_recall, eval_cfg.primary_k_ndcg
    history = TrainHistory()
    best_recall, best_state, patience = -1.0, None, 0

    for epoch in range(training_cfg.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in loader:
            batch = {key: v.to(device) for key, v in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                query, pos_item = model(batch)
                target_ids = batch["target"]
                cand_emb, cand_ids = pos_item, target_ids
                m = round(loss_cfg.mns_ratio * query.size(0))
                if m > 0:
                    neg_ids = neg_sampler.sample(m).to(device)
                    neg_emb = model.encode_item(neg_ids, cats[neg_ids])
                    cand_emb = torch.cat([pos_item, neg_emb], dim=0)
                    cand_ids = torch.cat([target_ids, neg_ids], dim=0)
                loss = in_batch_sampled_softmax(
                    query,
                    cand_emb,
                    cand_ids,
                    target_ids,
                    temperature=loss_cfg.temperature,
                    log_q=log_q,
                    mask_accidental_hits=loss_cfg.mask_accidental_hits,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg.get("grad_clip", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(len(loader), 1)
        recall, ndcg = _validate(model, splits, eval_cfg, device, k_recall, k_ndcg)
        history.train_loss.append(avg_loss)
        history.val_recall.append(recall)
        history.val_ndcg.append(ndcg)
        if logger is not None:
            logger(
                epoch,
                {
                    "train_loss": avg_loss,
                    f"val_recall@{k_recall}": recall,
                    f"val_ndcg@{k_ndcg}": ndcg,
                },
            )

        if recall > best_recall:
            best_recall, best_state, patience = recall, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= training_cfg.get("early_stopping_patience", 3):
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
