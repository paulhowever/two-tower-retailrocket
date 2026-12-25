"""The version 2 search on the tuning fold: a list of named runs, one table row per run.

Each run starts from another run (``base``) and changes some settings. A finished run is appended to
the table at once and skipped next time, so the search can be stopped and started again. Only the
fold ``tune`` is opened here; it does not contain the test period.
"""

from __future__ import annotations

import json
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from twotower.baselines import BASELINES
from twotower.data.splits import UnifiedSplits
from twotower.eval.protocol import EvaluationProtocol
from twotower.eval.slicing import build_slices
from twotower.index.build import build_item_index
from twotower.index.retrieve import retrieve
from twotower.pipeline import (
    fold_dir,
    load_selected,
    split_choice,
    training_inputs,
    v2_reports_dir,
)
from twotower.training.loop import train_two_tower
from twotower.training.seed import resolve_device

FOLD = "tune"
SLICES = {  # column of the table -> grouping and slice of the error analysis
    "rare": ("target's events in fit data", "5-19"),
    "middle": ("target's events in fit data", "20-99"),
    "frequent": ("target's events in fit data", "100+"),
    "one item": ("distinct items in context", "1"),
    "known pair": ("target seen with context in fit data", "yes"),
    "new pair": ("target seen with context in fit data", "no"),
}


def table_path(cfg) -> Path:
    return v2_reports_dir(cfg) / "tuning_two_tower.csv"


def work_dir(cfg) -> Path:
    """Lists, weights and training curves of the runs; not in Git."""
    return Path(cfg.paths.artifacts_dir) / "search_v2" / cfg.data.name


def resolve_runs(plan: dict) -> dict[str, dict]:
    """``{name: {group, seed, settings}}`` with the settings of the base run filled in."""
    runs: dict[str, dict] = {}
    for entry in plan["runs"]:
        base = runs[entry["base"]]["settings"] if entry.get("base") else plan["start"]
        change = entry.get("change") or {}
        unknown = set(change) - set(plan["start"])
        if unknown or entry["name"] in runs:
            raise ValueError(f"bad entry {entry['name']}: unknown settings {sorted(unknown)}")
        runs[entry["name"]] = {
            "group": entry["group"],
            "base": entry.get("base", ""),
            "change": change,
            "seed": entry.get("seed", 42),
            "settings": {**base, **change},
        }
    return runs


def finished(cfg) -> list[str]:
    path = table_path(cfg)
    return pd.read_csv(path)["run"].astype(str).tolist() if path.exists() else []


def _append(cfg, row: dict) -> None:
    path = table_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    temporary = path.with_suffix(".tmp")
    pd.DataFrame([*rows, row]).round(6).to_csv(temporary, index=False)
    temporary.replace(path)


def _commit() -> str:
    """The commit a run uses, marked if the code or the configs differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "--", "src", "configs", "scripts")
    return git("rev-parse", "--short", "HEAD") + ("-changed" if changed else "")


def baseline_lists(cfg, splits: UnifiedSplits, protocol: EvaluationProtocol) -> dict:
    """Lists of the baselines on the tuning fold, with the parameters chosen for version 1."""
    path = work_dir(cfg) / "baselines.npz"
    if not path.exists():
        contexts, k = protocol.eval_set.contexts, protocol.k_max
        lists = {
            name: BASELINES[name]().fit(splits, **load_selected(cfg, name)).recommend(contexts, k)
            for name in cfg.tuning.baselines
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **lists)
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def slice_scores(protocol: EvaluationProtocol, slices: dict, lists: np.ndarray) -> dict[str, float]:
    hits = protocol.per_session(lists)[f"recall@{protocol.cfg.primary_k_recall}"].to_numpy()
    out = {}
    for column, (grouping, name) in SLICES.items():
        mask = slices.get(grouping, {}).get(name)
        out[column] = float(hits[mask].mean()) if mask is not None and mask.any() else np.nan
    return out


def search(cfg, only: list[str] | None = None) -> None:
    device, code = resolve_device(cfg.device), _commit()
    splits = UnifiedSplits.load(fold_dir(cfg, FOLD))
    protocol = EvaluationProtocol(splits, cfg.eval)
    slices = build_slices(splits, protocol.eval_set, cfg.eval.slices)
    for name, lists in baseline_lists(cfg, splits, protocol).items():
        print(f"[search] {name} {protocol.primary(lists)} {slice_scores(protocol, slices, lists)}")
    recall = f"recall@{cfg.eval.primary_k_recall}"
    runs = resolve_runs(OmegaConf.to_container(cfg.search, resolve=True))

    for name, run in runs.items():
        if name in finished(cfg) or (only and name not in only):
            continue
        settings = run["settings"]
        print(f"[search] {name} (from {run['base'] or 'start'}) {run['change']}", flush=True)
        started = time.perf_counter()
        out = work_dir(cfg) / name
        out.mkdir(parents=True, exist_ok=True)
        best: dict = {"score": -1.0, "lists": None}

        def validate(model, best=best):
            contexts = protocol.eval_set.contexts
            lists = retrieve(model, contexts, build_item_index(model), protocol.k_max, device)
            scores = protocol.primary(lists)
            if scores[recall] > best["score"]:
                best |= {"score": scores[recall], "lists": lists}
            return scores

        row = {
            "run": name,
            "group": run["group"],
            "from": run["base"],
            "change": " ".join(f"{k}={v}" for k, v in run["change"].items()),
            "seed": run["seed"],
        }
        try:
            model, history = train_two_tower(
                splits,
                *split_choice(cfg, settings),
                seed=run["seed"],
                device=device,
                validate=validate,
                log=lambda line: print(line, flush=True),
                **training_inputs(cfg, FOLD, splits, settings),
            )
            top = max(history, key=lambda record: record[recall])
            row |= {k: v for k, v in top.items() if k not in ("epoch", "train_loss")}
            row |= slice_scores(protocol, slices, best["lists"])
            row |= {"best_epoch": top["epoch"], "epochs": len(history), "status": "ok"}
            np.savez_compressed(out / "lists.npz", lists=best["lists"].astype(np.int32))
            torch.save(model.state_dict(), out / "model_state.pt")
            (out / "run.json").write_text(
                json.dumps(
                    {"settings": settings, "seed": run["seed"], "history": history}, indent=1
                )
            )
        except (RuntimeError, ValueError) as error:
            traceback.print_exc()
            row |= {"status": f"failed: {type(error).__name__}"}
        row |= {
            "minutes": round((time.perf_counter() - started) / 60, 1),
            "finished": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "code": code,
        }
        _append(cfg, row)
        print(f"[search] {row}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()
