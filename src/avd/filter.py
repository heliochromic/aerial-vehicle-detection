"""Debug dataset (6th column is confidence) -> regular YOLO dataset."""

import shutil
from pathlib import Path


def filter_dataset(dataset_dir: Path, out_dir: Path, min_confidence: float, step: int) -> None:
    """Copy every `step`-th frame of each split, keeping boxes with confidence >= `min_confidence`."""
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists")

    frames = kept = total = 0
    for images_dir in sorted((dataset_dir / "images").iterdir()):
        split = images_dir.name
        (out_dir / "images" / split).mkdir(parents=True)
        (out_dir / "labels" / split).mkdir(parents=True)

        for image in sorted(images_dir.glob("*.jpg"))[::step]:
            label = Path("labels", split, f"{image.stem}.txt")
            rows = [line.split() for line in (dataset_dir / label).read_text().splitlines()]
            if any(len(row) != 6 for row in rows):
                shutil.rmtree(out_dir)
                raise SystemExit(f"not a debug dataset: expected 6 columns in {label}")

            lines = [" ".join(row[:5]) + "\n" for row in rows if float(row[5]) >= min_confidence]
            (out_dir / label).write_text("".join(lines))
            shutil.copy2(image, out_dir / "images" / split / image.name)
            frames += 1
            kept += len(lines)
            total += len(rows)

    shutil.copy2(dataset_dir / "dataset.yaml", out_dir)
    print(f"frames: {frames}, kept {kept}/{total} boxes\ndataset: {out_dir}")
