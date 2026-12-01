"""Grounding DINO -> YOLO labels."""

from pathlib import Path

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from avd.labelers.common import parse_prompt, pick_device, sliced_detector, write_dataset


def label(
    imgs_dir: Path,
    datasets_dir: Path,
    name: str | None,
    splits: list[str],
    model: str,
    prompt: str,
    box_threshold: float,
    text_threshold: float,
    sahi: bool,
    slice_width: int | None,
    slice_height: int | None,
    overlap: float | None,
    debug: bool,
) -> None:
    """Auto-label frames with Grounding DINO and save them as a YOLO dataset."""
    queries = parse_prompt(prompt)
    device = pick_device()

    if sahi:
        from sahi import AutoDetectionModel

        detector = AutoDetectionModel.from_pretrained(
            model_type="huggingface",
            model_path=model,
            device=device,
            confidence_threshold=box_threshold,
            text_labels=queries,
            text_threshold=text_threshold,
        )
        detect = sliced_detector(detector, slice_width, slice_height, overlap)
    else:
        detect = _full_frame_detector(model, queries, device, box_threshold, text_threshold)

    write_dataset(detect, queries, imgs_dir, datasets_dir, name, splits, debug)


def _full_frame_detector(model, queries, device, box_threshold, text_threshold):
    """Return `detect(image) -> [((x0, y0, x1, y1), score, phrase)]` that sees the whole frame at once."""
    processor = AutoProcessor.from_pretrained(model)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(model).to(device)

    def detect(image):
        inputs = processor(images=image, text=[queries], return_tensors="pt").to(detector.device)
        with torch.no_grad():
            outputs = detector(**inputs)

        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        return [
            (box.tolist(), score.item(), phrase)
            for box, score, phrase in zip(result["boxes"], result["scores"], result["text_labels"])
        ]

    return detect
