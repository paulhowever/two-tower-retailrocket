"""Run the unified evaluation protocol over all models and write the comparison table."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import evaluate


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
