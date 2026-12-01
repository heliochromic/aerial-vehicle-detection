"""Parts shared by all labelers.

A detector is `detect(image) -> [((x0, y0, x1, y1), score, phrase)]`.
"""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm


def parse_prompt(prompt: str) -> list[str]:
    """'car. truck.' -> ['car', 'truck']"""
    return [q.strip().lower() for q in prompt.split(".") if q.strip()]


def pick_device() -> str:
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"device: {device}")
    return device


def sliced_detector(detector, slice_width, slice_height, overlap, excluded_classes=None):
    """Run a SAHI detection model on overlapping tiles plus the whole frame."""
    from sahi.predict import get_sliced_prediction

    def detect(image):
        result = get_sliced_prediction(
            image,
            detector,
            slice_height=slice_height,
            slice_width=slice_width,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            postprocess_type="NMS",
            postprocess_class_agnostic=True,
            exclude_classes_by_name=excluded_classes,
            verbose=0,
        )
        return [(p.bbox.to_xyxy(), p.score.value, p.category.name) for p in result.object_prediction_list]

    return detect


def write_dataset(
    detect,
    queries: list[str],
    imgs_dir: Path,
    datasets_dir: Path,
    name: str | None,
    splits: list[str],
    debug: bool,
) -> None:
    """Label every frame with `detect` and save a YOLO dataset."""
    classes = list(queries)

    root = datasets_dir / (name or datetime.now(UTC).strftime("%Y%m%d%H%M%SZ"))
    for split in splits:
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        paths = sorted((imgs_dir / split).glob("*.jpg"))
        for path in tqdm(paths, desc=f"labeling {split}", unit="img"):
            shutil.copy2(path, images_dir / path.name)
            image = Image.open(path).convert("RGB")

            width, height = image.size
            lines = []
            for (x0, y0, x1, y1), score, phrase in detect(image):
                class_id = 0
                if len(queries) > 1:
                    phrase = phrase or "unknown"
                    if phrase not in classes:
                        classes.append(phrase)
                    class_id = classes.index(phrase)
                x0, x1 = max(x0, 0), min(x1, width)
                y0, y1 = max(y0, 0), min(y1, height)
                lines.append(
                    f"{class_id} {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
                    f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
                    + (f" {score:.6f}\n" if debug else "\n")
                )
            (labels_dir / f"{path.stem}.txt").write_text("".join(lines))

    _write_data_yaml(root, classes)
    print(f"dataset: {root}")


def _write_data_yaml(root: Path, classes: list[str]) -> None:
    """Write the Ultralytics dataset config, listing every split found in `root/images`."""
    splits = sorted(p.name for p in (root / "images").iterdir() if p.is_dir())
    lines = [f"{split}: {json.dumps(f'images/{split}')}" for split in splits]
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(name)}" for i, name in enumerate(classes)]
    (root / "dataset.yaml").write_text("\n".join(lines) + "\n")
