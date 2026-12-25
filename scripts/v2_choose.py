"""Choose between the finalists of version 2 and set the hybrid, on the tuning fold only."""

import json

import hydra
from omegaconf import DictConfig

from twotower import version2


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(json.dumps(version2.choose(cfg), indent=2))


if __name__ == "__main__":
    main()
