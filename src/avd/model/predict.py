"""Inference and demo video."""

from pathlib import Path


def predict(
    source: Path,
    weights: Path,
    conf: float,
    out: Path,
) -> None:
    raise NotImplementedError("model.predict.predict")
