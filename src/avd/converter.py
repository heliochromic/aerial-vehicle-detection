"""Debug dataset (6th column is confidence) -> regular YOLO dataset without confidence.

Classes are kept as they are; with `single_class` they are all merged into `vehicle`.
With `val`, train frames whose file name starts with it become the `val` split.
Without it, `val` in dataset.yaml points to the train frames, as Ultralytics requires one.
"""

import shutil
from pathlib import Path

import yaml


def convert(
    dataset_dir: Path, out_dir: Path, min_confidence: float, step: int, single_class: bool, val: str | None
) -> None:
    """Copy every `step`-th frame of each split, keeping boxes with confidence >= `min_confidence`."""
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists")

    frames = [] 
    for images_dir in sorted((dataset_dir / "images").iterdir()):
        split = images_dir.name
        for image in sorted(images_dir.glob("*.jpg"))[::step]:
            to_val = val and split == "train" and image.name.startswith(val)
            frames.append((split, "val" if to_val else split, image))

    splits = sorted({split for _, split, _ in frames})
    if val:
        if any(source == "val" for source, _, _ in frames):
            raise SystemExit(f"{dataset_dir} already has a val split, rename it to test")
        if not {"train", "val"} <= set(splits):
            raise SystemExit(f"--val {val} must match some, but not all, train frames")

    kept = total = 0
    for source, split, image in frames:
        label = Path("labels", source, f"{image.stem}.txt")
        rows = [line.split() for line in (dataset_dir / label).read_text().splitlines()]
        if any(len(row) != 6 for row in rows):
            shutil.rmtree(out_dir, ignore_errors=True)
            raise SystemExit(f"not a debug dataset: expected 6 columns in {label}")

        lines = [
            " ".join(["0" if single_class else row[0], *row[1:5]]) + "\n"
            for row in rows
            if float(row[5]) >= min_confidence
        ]
        for kind in ("images", "labels"):
            (out_dir / kind / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split / label.name).write_text("".join(lines))
        shutil.copy2(image, out_dir / "images" / split / image.name)
        kept += len(lines)
        total += len(rows)

    names = {0: "vehicle"} if single_class else yaml.safe_load((dataset_dir / "dataset.yaml").read_text())["names"]
    config = {split: f"images/{split}" for split in splits}
    config.setdefault("val", "images/train")
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump({**config, "names": names}, sort_keys=False))

    counts = ", ".join(f"{split} {sum(s == split for _, s, _ in frames)}" for split in splits)
    print(f"frames: {counts}; kept {kept}/{total} boxes\ndataset: {out_dir}")
