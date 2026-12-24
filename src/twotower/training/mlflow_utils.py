"""Log finished runs to MLflow; a no-op when tracking is switched off."""

from __future__ import annotations


def log_run(cfg, name: str, params: dict, metrics: dict[str, float]) -> None:
    if not cfg.mlflow.enabled:
        return
    import mlflow

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=f"{cfg.data.name}-{name}"):
        mlflow.log_params(params)
        # MLflow does not accept "@" in metric names
        mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items()})
