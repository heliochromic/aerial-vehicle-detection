"""FiftyOne: review labels and save the fixes back to the YOLO files."""

from pathlib import Path

import fiftyone as fo
import yaml


def view(dataset_dir: Path, splits: list[str], port: int, color: str = "#FF00FF") -> None:
    dataset = fo.Dataset()

    for split in splits:
        dataset.add_dir(
            dataset_dir=str(dataset_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            split=split,
            tags=split,
        )

    multiclass = len(dataset.distinct("ground_truth.detections.label")) > 1
    if not multiclass:
        dataset.set_field("ground_truth.detections.label", None).save()

    dataset.app_config.color_scheme = fo.ColorScheme(
        color_by="value" if multiclass else "field",
        fields=[{"path": "ground_truth", "fieldColor": color}],
    )
    dataset.save()

    try:
        fo.launch_app(dataset, port=port).wait()
    finally:
        _save(dataset)


def _save(dataset: fo.Dataset) -> None:
    """Write the boxes shown in FiftyOne to the label files of a dataset without confidence."""
    dataset.reload()
    for sample in dataset:
        image = Path(sample.filepath)
        names = yaml.safe_load((image.parents[2] / "dataset.yaml").read_text())["names"]
        ids = {name: i for i, name in names.items()}

        lines = []
        for box in sample.ground_truth.detections:
            if box.confidence is not None:
                raise SystemExit("this dataset has confidence: edit the one made by `convert`")
            x, y, w, h = box.bounding_box
            lines.append(f"{ids.get(box.label, 0)} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}\n")
        (image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt").write_text("".join(lines))