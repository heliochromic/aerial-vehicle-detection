"""Evaluation of trained weights on the val and test splits."""

import json
from datetime import UTC, datetime
from pathlib import Path

import yaml
from PIL import Image
from ultralytics import YOLO

from avd.eval.metrics import evaluate


def long_side(images_dir: Path) -> int:
    """Longest image side: with it as `imgsz`, neither landscape nor portrait frames are downscaled."""
    sides = []
    for image in images_dir.glob("*.jpg"):
        with Image.open(image) as opened:
            sides.append(max(opened.size))
    if not sides:
        raise SystemExit(f"no frames in {images_dir}")
    return max(sides)


def new_run_dir(out_dir: Path, dataset_yaml: Path) -> Path:
    """Results folder `<out_dir>/<dataset>/<UTC time>`."""
    return out_dir.absolute() / dataset_yaml.parent.name / datetime.now(UTC).strftime("%Y%m%d%H%M%SZ")


def evaluate_splits(
    weights: Path, config: dict, run_dir: Path, common: dict, dfov: float, lengths: dict,
    conf: float | None = None, splits: tuple[str, ...] = ("val", "test"),
) -> None:
    """Evaluate the weights on the splits and save the metrics of each one, also by distance."""
    for split in splits:
        if split in config:
            metrics = YOLO(weights).val(split=split, name=split, **common)
            (run_dir / split / "metrics.json").write_text(json.dumps(metrics.results_dict, indent=2) + "\n")
    evaluate(
        weights, Path(common["data"]).parent, config, run_dir, dfov, lengths, common["imgsz"], common["device"],
        conf, splits,
    )


def val(
    dataset_yaml: Path, weights: Path, imgsz: int | None, batch: int, device: str, out_dir: Path,
    dfov: float, lengths: list[tuple[str, float]], conf: float | None,
) -> None:
    """Evaluate existing weights without training."""
    dataset_yaml = dataset_yaml.absolute()
    config = yaml.safe_load(dataset_yaml.read_text())
    if imgsz is None:
        imgsz = long_side(dataset_yaml.parent / config["train"])
        print(f"imgsz: {imgsz}")

    run_dir = new_run_dir(out_dir, dataset_yaml)
    common = dict(
        data=str(dataset_yaml), imgsz=imgsz, batch=batch, device=device, project=str(run_dir), single_cls=True
    )
    evaluate_splits(weights, config, run_dir, common, dfov, dict(lengths), conf)
    print(f"weights: {weights}\nresults: {run_dir}")
