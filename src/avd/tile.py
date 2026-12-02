"""Video -> copy at the same resolution with every frame tiled 2x2, so objects are half the size."""

import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SUFFIX = "22"  # appended to the video's first number: 3405804-hd_... -> 340580422-hd_...


def original_name(name: str) -> str:
    """Name of the video that a tiled copy called `name` would come from; other names are unchanged."""
    return re.sub(rf"^(\d+){SUFFIX}(?!\d)", r"\1", name)


def tile(video: Path) -> None:
    """Save a 2x2 copy of `video` in the same folder."""
    name, count = re.subn(r"^\d+", rf"\g<0>{SUFFIX}", video.stem)
    if not count:
        raise SystemExit(f"{video.name} does not start with a number")
    target = video.with_name(f"{name}.mp4")
    if target.exists():
        raise SystemExit(f"{target} already exists")

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {video}")

    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if size[0] % 2 or size[1] % 2:
        raise SystemExit(f"{video.name}: width and height must be even, got {size}")
    # the same fps and frame count keep frame numbers and times equal to the source's
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), capture.get(cv2.CAP_PROP_FPS), size)
    if not writer.isOpened():
        raise SystemExit(f"cannot write video: {target}")

    try:
        with tqdm(desc=target.name, unit="frame") as progress:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                small = cv2.resize(frame, (size[0] // 2, size[1] // 2), interpolation=cv2.INTER_AREA)
                writer.write(np.tile(small, (2, 2, 1)))
                progress.update()
    finally:
        writer.release()
        capture.release()
    print(f"saved: {target}")
