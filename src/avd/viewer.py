"""FiftyOne: review, fix and export labels."""

from pathlib import Path

import fiftyone as fo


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

    fo.launch_app(dataset, port=port).wait()