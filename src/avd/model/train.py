"""Training with Ultralytics."""

from pathlib import Path


def train(
    data: Path,
    model: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    out_dir: Path,
) -> None:
    raise NotImplementedError("model.train.train")
