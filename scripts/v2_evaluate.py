"""Second reading of the test period: version 2, the hybrid and everything of the first reading."""

import hydra
from omegaconf import DictConfig

from twotower import version2


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    version2.evaluate(cfg)


if __name__ == "__main__":
    main()
