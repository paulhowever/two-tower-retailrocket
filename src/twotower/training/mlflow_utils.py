"""Minimal MLflow wrapper that degrades to a no-op when tracking is disabled."""

from __future__ import annotations

from contextlib import contextmanager

try:
    import mlflow

    _HAS_MLFLOW = True
except ImportError:  # pragma: no cover
    _HAS_MLFLOW = False


@contextmanager
def mlflow_run(cfg, run_name: str | None = None):
    """Context manager yielding an active run, or a no-op if MLflow is disabled/absent."""
    enabled = _HAS_MLFLOW and getattr(cfg.mlflow, "enabled", False)
    if not enabled:
        yield None
        return
    try:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        mlflow.set_experiment(cfg.mlflow.experiment)
    except Exception as exc:
        print(f"[mlflow] tracking disabled ({exc})")
        yield None
        return
    with mlflow.start_run(run_name=run_name):
        yield mlflow


def log_params(active, params: dict) -> None:
    if active is not None:
        active.log_params({k: str(v) for k, v in params.items()})


def log_metrics(active, metrics: dict, step: int | None = None) -> None:
    if active is not None:
        active.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)


def log_artifact(active, path: str) -> None:
    if active is not None:
        active.log_artifact(path)
