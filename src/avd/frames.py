"""Videos -> every N-th frame."""

from pathlib import Path

import cv2
from tqdm import tqdm

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def extract(video_dir: Path, imgs_dir: Path, stride: int) -> None:
    """Save every `stride`-th frame of each video in `video_dir` into `imgs_dir` as JPEG."""

    videos = sorted(p for p in video_dir.glob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        raise SystemExit(f"no videos found in {video_dir}")

    imgs_dir.mkdir(parents=True, exist_ok=True)
    for video in videos:
        _extract_video(video, imgs_dir, stride)


def _extract_video(source: Path, imgs_dir: Path, stride: int) -> None:
    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise SystemExit(f"cannot open video: {source}")

    index = saved = 0
    # the frame count comes from the container metadata and may be approximate
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = tqdm(total=total if total > 0 else None, desc=source.name, unit="frame")
    try:
        while video.grab():
            if index % stride == 0:
                ok, frame = video.retrieve()
                path = imgs_dir / f"{source.stem}_{index:06d}.jpg"
                if not ok or not cv2.imwrite(str(path), frame):
                    raise SystemExit(f"failed to save frame {index} to {path}")
                saved += 1
            index += 1
            progress.update()
    finally:
        progress.close()
        video.release()

    if saved == 0:
        raise SystemExit(f"no frames read from {source}")
    print(f"{source.name}: saved {saved} of {index} frames to {imgs_dir}")
