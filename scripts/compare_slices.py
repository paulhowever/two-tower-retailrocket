"""Intervals for differences on slices, computed from the lists saved by `evaluate.py`."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import compare_slices


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    compare_slices(cfg)


if __name__ == "__main__":
    main()
