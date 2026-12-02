"""Detector -> copy of a video with the boxes drawn on every frame."""

from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO

COLOR = (255, 0, 255)  # BGR, as the boxes in FiftyOne


def predict(source: Path, weights: Path, conf: float, out: Path) -> None:
    """Save `source` to `out` with the detections of `weights` at confidence `conf`."""
    if out.exists():
        raise SystemExit(f"{out} already exists")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {source}")
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), capture.get(cv2.CAP_PROP_FPS), (width, height))
    if not writer.isOpened():
        raise SystemExit(f"cannot write video: {out}")

    model = YOLO(weights)
    thickness = max(1, round(max(width, height) / 960))
    try:
        with tqdm(total=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None, desc=out.name, unit="frame") as progress:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                # the same inference settings as in the evaluation; the long side as imgsz keeps small boxes
                found = model.predict(frame, conf=conf, imgsz=max(width, height), agnostic_nms=True, verbose=False)[0]
                for x0, y0, x1, y1 in found.boxes.xyxy.round().int().tolist():
                    cv2.rectangle(frame, (x0, y0), (x1, y1), COLOR, thickness)
                writer.write(frame)
                progress.update()
    finally:
        writer.release()
        capture.release()
    print(f"saved: {out}")
