"""The task's table of metrics by distance bin, saved to `<run_dir>/<split>/distance_metrics.csv`.

Frames must be named like `clip_30fps_000012.jpg`, as `avd frames` does: the last number is
the frame's index in the video. It gives the frame's time and the step between kept frames.
"""

import csv
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou, compute_ap

from avd.eval.distance import BINS_M, bin_of, estimate

MATCH_IOU = 0.5


def match_images(model: YOLO, images: list[Path], names: dict, dfov: float, lengths: dict, **predict):
    """Return ground truth as `(bin, clip, seconds)` and predictions as `(conf, is_tp, bin, clip, seconds)`."""
    truths, preds = [], []
    for image in images:
        clip, fps, number = re.fullmatch(r"(.+_(\d+)fps)_(\d+)", image.stem).groups()
        when = (clip, int(number) / int(fps))
        with Image.open(image) as opened:
            width, height = size = opened.size

        boxes, bins = [], []
        label = image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt"
        for line in label.read_text().splitlines():
            cls, x, y, w, h = map(float, line.split())
            boxes.append([(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height])
            bins.append(bin_of(estimate(max(w * width, h * height), size, lengths[names[int(cls)]], dfov)))
        truths += [(distance_bin, *when) for distance_bin in bins]

        # a low conf keeps the whole precision-recall curve; detections come sorted by confidence
        found = model.predict(image, conf=0.001, agnostic_nms=True, verbose=False, **predict)[0].boxes.cpu()
        iou = box_iou(torch.tensor(boxes).reshape(-1, 4), found.xyxy)
        for j, (xyxy, conf) in enumerate(zip(found.xyxy.tolist(), found.conf.tolist())):
            i = int(iou[:, j].argmax()) if boxes else None
            if i is not None and iou[i, j] >= MATCH_IOU:
                preds.append((conf, True, bins[i], *when))  # a TP belongs to the bin of its ground truth
                iou[i] = -1  # each ground truth box is matched once
            else:  # a FP has no ground truth: its own box, as a car
                side = max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1], 1e-6)
                preds.append((conf, False, bin_of(estimate(side, size, lengths["car"], dfov)), *when))
    return truths, sorted(preds, key=lambda p: -p[0])


def _best_conf(truths: list, preds: list) -> float:
    """Confidence with the highest F1 over all boxes, whatever their distance."""
    if not any(p[1] for p in preds):
        raise SystemExit("cannot choose a confidence threshold: nothing is detected on val")
    tp = np.cumsum([p[1] for p in preds])
    return preds[int((tp / (np.arange(1, len(preds) + 1) + len(truths))).argmax())][0]


def _first_detection(truths: list, kept: list) -> float | None:
    """Seconds from the first vehicle seen to the first one detected, averaged over clips with a detection."""
    delays = []
    for clip in {t[1] for t in truths}:
        detected = [p[4] for p in kept if p[1] and p[3] == clip]
        if detected:
            delays.append(min(detected) - min(t[2] for t in truths if t[1] == clip))
    return float(np.mean(delays)) if delays else None


def _video_seconds(images: list[Path]) -> float:
    """Video time the frames cover. Each stands for `step / fps` seconds, skipped frames included.

    A clip's step is the smallest gap between its frame numbers: 24 for `..._000000` and `..._000024`.
    A clip with a single frame takes the smallest step of the other clips.
    """
    clips = {}
    for image in images:
        clip, fps, number = re.fullmatch(r"(.+_(\d+)fps)_(\d+)", image.stem).groups()
        clips.setdefault((clip, int(fps)), []).append(int(number))

    steps = {}
    for key, numbers in clips.items():
        numbers.sort()
        if len(numbers) > 1:
            steps[key] = min(b - a for a, b in zip(numbers, numbers[1:]))
    if not steps:
        raise SystemExit("cannot find the frame step: no clip has two or more frames")

    fallback = min(steps.values())
    return sum(len(numbers) * steps.get(key, fallback) / key[1] for key, numbers in clips.items())


def _bin_metrics(truths: list, preds: list, conf: float, seconds: float) -> dict:
    """Metrics of one bin, given its ground truth and predictions. None where there is no data."""
    kept = [p for p in preds if p[0] >= conf]
    tp = sum(p[1] for p in kept)

    ap = None
    if truths:
        hits = np.cumsum([p[1] for p in preds])
        ap = compute_ap(hits / len(truths), hits / np.arange(1, hits.size + 1))[0] if preds else 0.0

    return {
        "Detection rate TP / (TP + FN)": tp / len(truths) if truths else None,
        "Precision TP / (TP + FP)": tp / len(kept) if kept else None,
        # per minute of source video, counting FP only on the evaluated frames
        "False alarms / min FP x 60 x fps / (N_frames x step)": (len(kept) - tp) * 60 / seconds,
        "Time to first detection, s": _first_detection(truths, kept),
        "mAP@0.5": ap,
        "TP": tp,
        "FP": len(kept) - tp,
        "Ground truth": len(truths),
    }


def save_table(path: Path, truths: list, preds: list, conf: float, images: list[Path]) -> None:
    """Save the metrics by distance bin of matched `images` at one confidence threshold."""
    seconds = _video_seconds(images)
    columns = {
        f"{low}-{high} m": _bin_metrics(
            [t for t in truths if t[0] == (low, high)],
            [p for p in preds if p[2] == (low, high)],
            conf,
            seconds,
        )
        for low, high in BINS_M
    }

    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Metric", *columns])
        for metric in next(iter(columns.values())):
            values = (column[metric] for column in columns.values())
            writer.writerow(
                [metric, *("n/a" if v is None else v if isinstance(v, int) else f"{v:.2f}" for v in values)]
            )


def pooled_threshold(folds: list[tuple[list, list]]) -> tuple[list, list, float]:
    """Pool `(truths, preds)` of several held-out sets and choose one threshold on all of them."""
    truths = [t for fold_truths, _ in folds for t in fold_truths]
    preds = sorted((p for _, fold_preds in folds for p in fold_preds), key=lambda p: -p[0])
    return truths, preds, _best_conf(truths, preds)


def evaluate(
    weights: Path,
    dataset_dir: Path,
    config: dict,
    run_dir: Path,
    dfov: float,
    lengths: dict,
    imgsz: int,
    device: str,
    conf: float | None,
    splits: tuple[str, ...],
) -> None:
    """Evaluate the splits by distance. Without `conf` it is chosen on val, so test takes no part in it."""
    model = YOLO(weights)
    images = {s: sorted((dataset_dir / config[s]).glob("*.jpg")) for s in splits if s in config}
    results = {
        split: match_images(model, files, config["names"], dfov, lengths, imgsz=imgsz, device=device)
        for split, files in images.items()
    }
    source = "given"
    if conf is None:
        conf, source = _best_conf(*results["val"]), "chosen on val"

    for split, (truths, preds) in results.items():
        path = run_dir / split / "distance_metrics.csv"
        save_table(path, truths, preds, conf, images[split])
        print(f"confidence {conf:.3f}, {source}; distance metrics: {path}")
