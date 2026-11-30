"""Grounding DINO -> YOLO labels."""

from pathlib import Path


def label(
    dataset_dir: Path,
    split: str,
    model: str,
    prompt: str,
    box_threshold: float,
    text_threshold: float,
) -> None:
    raise NotImplementedError("labeling.label")
