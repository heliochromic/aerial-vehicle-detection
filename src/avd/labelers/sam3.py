"""SAM3 -> YOLO labels."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list
from torchvision.ops import nms
from transformers import Sam3Model, Sam3Processor

from avd.labelers.common import parse_prompt, pick_device, sliced_detector, write_dataset

NMS_IOU = 0.5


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
    """Auto-label frames with SAM 3 text prompts and save them as a YOLO dataset."""
    queries = parse_prompt(prompt)
    device = pick_device()
    detect = _full_frame_detector(model, queries, device, box_threshold)

    if sahi:
        detector = _SahiSam3(detect, queries, device=device, confidence_threshold=box_threshold)
        detect = sliced_detector(detector, slice_width, slice_height, overlap)

    write_dataset(detect, queries, imgs_dir, datasets_dir, name, splits, debug)


def _full_frame_detector(model, queries, device, threshold):
    """Return `detect(image) -> [((x0, y0, x1, y1), score, phrase)]` that sees the whole frame at once."""
    processor = Sam3Processor.from_pretrained(model)
    detector = Sam3Model.from_pretrained(model).to(device).eval()

    texts = []
    for query in queries:
        inputs = processor(text=query, return_tensors="pt").to(device)
        with torch.no_grad():
            embeds = detector.get_text_features(**inputs, return_dict=True)
        texts.append((embeds, inputs["attention_mask"]))

    def detect(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        boxes, scores, phrases = [], [], []
        with torch.no_grad():
            vision_embeds = detector.get_vision_features(pixel_values=inputs["pixel_values"])
            for query, (text_embeds, attention_mask) in zip(queries, texts):
                outputs = detector(
                    vision_embeds=vision_embeds, text_embeds=text_embeds, attention_mask=attention_mask
                )
                result = processor.post_process_object_detection(
                    outputs, threshold=threshold, target_sizes=[image.size[::-1]]
                )[0]
                boxes.append(result["boxes"])
                scores.append(result["scores"])
                phrases += [query] * len(result["scores"])

        boxes, scores = torch.cat(boxes).float(), torch.cat(scores).float()
        keep = nms(boxes, scores, NMS_IOU) if len(queries) > 1 else range(len(phrases))
        return [(boxes[i].tolist(), scores[i].item(), phrases[i]) for i in map(int, keep)]

    return detect


class _SahiSam3(DetectionModel):

    def __init__(self, detect, queries, **kwargs):
        self._detect = detect
        self._queries = queries
        super().__init__(load_at_init=False, **kwargs)
        self.model = detect
        self.category_mapping = dict(enumerate(queries))

    def perform_inference(self, image: np.ndarray) -> None:
        self._original_shapes = [image.shape]
        self._original_predictions = self._detect(Image.fromarray(image))

    def _create_object_prediction_list_from_original_predictions(
        self, shift_amount_list=[[0, 0]], full_shape_list=None
    ) -> None:
        shift_amount = fix_shift_amount_list(shift_amount_list)[0]
        full_shape = fix_full_shape_list(full_shape_list)
        height, width = self._original_shapes[0][:2]

        predictions = []
        for (x0, y0, x1, y1), score, phrase in self._original_predictions:
            bbox = [max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)]
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                continue
            predictions.append(
                ObjectPrediction(
                    bbox=bbox,
                    category_id=self._queries.index(phrase),
                    category_name=phrase,
                    score=score,
                    shift_amount=shift_amount,
                    full_shape=full_shape[0] if full_shape else None,
                )
            )
        self._object_prediction_list_per_image = [predictions]
