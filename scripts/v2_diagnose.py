"""Count what version 1 was trained on, on the tuning fold."""

import hydra
from omegaconf import DictConfig

from twotower.diagnosis import diagnose


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(diagnose(cfg).to_string())


if __name__ == "__main__":
    main()
