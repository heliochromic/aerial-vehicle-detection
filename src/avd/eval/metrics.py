"""Metrics for the 0-200 m and 200-400 m bands."""

from pathlib import Path


def evaluate(
    dataset_dir: Path,
    splits: list[str],
    weights: Path,
    conf: float,
    hfov: float,
    car_length: float,
    bands: list[float],
) -> None:
    raise NotImplementedError("eval.metrics.evaluate")
