"""Score every model once on the test period and write the report tables."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import evaluate


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    evaluate(cfg)


if __name__ == "__main__":
    main()
