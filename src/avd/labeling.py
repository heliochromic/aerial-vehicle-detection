"""Grounding DINO -> YOLO labels."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def label(
    imgs_dir: Path,
    datasets_dir: Path,
    name: str | None,
    splits: list[str],
    model: str,
    prompt: str,
    class_name: str,
    box_threshold: float,
    text_threshold: float,
    confidence: bool,
    sahi: bool,
    slice_width: int | None,
    slice_height: int | None,
    overlap: float | None,
) -> None:
    queries = [q.strip().lower() for q in prompt.split(".") if q.strip()]

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"device: {device}")

    if sahi:
        detect = _sliced_detector(
            model, queries, device, box_threshold, text_threshold, slice_width, slice_height, overlap
        )
    else:
        detect = _full_frame_detector(model, queries, device, box_threshold, text_threshold)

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
            for (x0, y0, x1, y1), score in detect(image):
                x0, x1 = max(x0, 0), min(x1, width)
                y0, y1 = max(y0, 0), min(y1, height)
                lines.append(
                    f"0 {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
                    f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
                    + (f" {score:.6f}\n" if confidence else "\n")
                )
            (labels_dir / f"{path.stem}.txt").write_text("".join(lines))

    _write_data_yaml(root, [class_name])
    print(f"dataset: {root}")


def _full_frame_detector(model, queries, device, box_threshold, text_threshold):
    """Return `detect(image) -> [((x0, y0, x1, y1), score)]` that sees the whole frame at once."""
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
        return [(box.tolist(), score.item()) for box, score in zip(result["boxes"], result["scores"])]

    return detect


def _sliced_detector(
    model, queries, device, box_threshold, text_threshold, slice_width, slice_height, overlap
):
    """Same as `_full_frame_detector`, but with SAHI: overlapping tiles plus the whole frame."""
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    detector = AutoDetectionModel.from_pretrained(
        model_type="huggingface",
        model_path=model,
        device=device,
        confidence_threshold=box_threshold,
        text_prompt=" ".join(f"{q}." for q in queries),
        text_threshold=text_threshold,
    )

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
            verbose=0,
        )
        return [(p.bbox.to_xyxy(), p.score.value) for p in result.object_prediction_list]

    return detect


def _write_data_yaml(root: Path, classes: list[str]) -> None:
    """Write the Ultralytics dataset config, listing every split found in `root/images`."""
    splits = sorted(p.name for p in (root / "images").iterdir() if p.is_dir())
    lines = [f"{split}: {json.dumps(f'images/{split}')}" for split in splits]
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(name)}" for i, name in enumerate(classes)]
    (root / "dataset.yaml").write_text("\n".join(lines) + "\n")
