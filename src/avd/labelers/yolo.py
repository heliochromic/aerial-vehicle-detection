"""YOLO (COCO weights) -> YOLO labels."""

from pathlib import Path

from ultralytics import YOLO

from avd.labelers.common import parse_prompt, pick_device, sliced_detector, write_dataset


def label(
    imgs_dir: Path,
    datasets_dir: Path,
    name: str | None,
    splits: list[str],
    model: str,
    prompt: str,
    box_threshold: float,
    sahi: bool,
    slice_width: int | None,
    slice_height: int | None,
    overlap: float | None,
    debug: bool,
) -> None:
    """Auto-label frames with YOLO, merging the classes named in the prompt into `vehicle`."""
    queries = parse_prompt(prompt)
    device = pick_device()
    detector = YOLO(model)

    class_ids = {name: i for i, name in detector.names.items()}
    if unknown := [q for q in queries if q not in class_ids]:
        raise SystemExit(f"{model} has no classes {unknown}; available: {', '.join(class_ids)}")

    if sahi:
        from sahi import AutoDetectionModel

        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model=detector, device=device, confidence_threshold=box_threshold
        )
        excluded = [name for name in class_ids if name not in queries]
        detect = sliced_detector(sahi_model, slice_width, slice_height, overlap, excluded)
    else:

        def detect(image):
            result = detector.predict(
                image,
                classes=[class_ids[q] for q in queries],
                conf=box_threshold,
                agnostic_nms=True,
                device=device,
                verbose=False,
            )[0]
            return [
                (box.xyxy[0].tolist(), box.conf.item(), detector.names[int(box.cls)])
                for box in result.boxes
            ]

    write_dataset(detect, ["vehicle"], imgs_dir, datasets_dir, name, splits, debug)
