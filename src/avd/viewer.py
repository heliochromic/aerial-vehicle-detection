"""FiftyOne: review, fix and export labels."""

from pathlib import Path

import fiftyone as fo

def view(
    dataset_dir: Path,
    splits: list[str],
    port: int,
) -> None:
    dataset = fo.Dataset()

    for split in splits:
        dataset.add_dir(
            dataset_dir=str(dataset_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            split=split,
            tags=split,
        )

    dataset.set_field("ground_truth.detections.label", None).save()

    fo.launch_app(dataset, port=port).wait()