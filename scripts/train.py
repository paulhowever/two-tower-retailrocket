"""Train the two-tower model (Hydra entrypoint).

Examples:
    python scripts/train.py                       # defaults (sasrec + logQ + MNS)
    python scripts/train.py model=mean            # the order-agnostic baseline encoder
    python scripts/train.py -m model=mean,gru,sasrec loss.logq_correction=true,false
"""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import train
from twotower.training.mlflow_utils import log_params, mlflow_run


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    with mlflow_run(cfg, run_name=f"{cfg.data.name}-{cfg.model.name}") as active:
        log_params(
            active,
            {
                "model": cfg.model.name,
                "encoder": cfg.model.encoder,
                "logq": cfg.loss.logq_correction,
                "mns_ratio": cfg.loss.mns_ratio,
            },
        )
        train(cfg)


if __name__ == "__main__":
    main()
