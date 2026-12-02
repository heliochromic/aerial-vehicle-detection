"""Leave-one-clip-out cross-validation (`avd cv`) and the final model (`avd final`)."""

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import yaml
from ultralytics import YOLO

from avd.eval.metrics import match_images, pooled_threshold, save_table
from avd.model.train import fit
from avd.model.val import evaluate_splits, long_side, new_run_dir
from avd.tile import original_name


def _make_fold(root: Path, dataset_dir: Path, clips: dict, held_out: str, names: dict) -> tuple[Path, list[Path]]:
    """Copy one fold. The held-out frames are not in its dataset.yaml, so training never sees them."""
    for clip, images in clips.items():
        split = "heldout" if clip == held_out else "train"
        for image in images:
            label = dataset_dir / "labels" / image.parent.name / f"{image.stem}.txt"
            for kind, source in (("images", image), ("labels", label)):
                (root / kind / split).mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, root / kind / split)

    # the held-out clip is the val split, so training logs show how the model does on it.
    # Nothing is chosen with it: every fold trains for the same epochs and `last.pt` is used.
    path = root / "dataset.yaml"
    path.write_text(yaml.safe_dump({"train": "images/train", "val": "images/heldout", "names": names}))
    return path, sorted((root / "images" / "heldout").glob("*.jpg"))


def _train_last(dataset_yaml: Path, project: Path, settings: dict) -> Path:
    """Train for exactly `epochs` and return `last.pt`."""
    return fit(
        Path(settings["model"]), settings["pretrained"], settings["scale"],
        data=str(dataset_yaml), project=str(project), patience=settings["epochs"],
        **{key: settings[key] for key in ("epochs", "imgsz", "batch", "seed", "device")},
    ).last


def cross_validate(
    dataset_yaml: Path, model: Path, pretrained: Path | None, epochs: int, imgsz: int | None, batch: int,
    scale: list[float], seed: int, device: str, out_dir: Path, dfov: float, lengths: list[tuple[str, float]],
) -> None:
    """Hold out each clip in turn, then choose one threshold on the pooled held-out predictions."""
    dataset_yaml = dataset_yaml.absolute()
    config = yaml.safe_load(dataset_yaml.read_text())
    if config.get("val", config["train"]) != config["train"]:
        raise SystemExit("cv needs every training clip in train: this dataset has a separate val split")

    images_dir = dataset_yaml.parent / config["train"]
    frames = {image: re.sub(r"_\d+$", "", image.stem) for image in sorted(images_dir.glob("*.jpg"))}
    names = set(frames.values())
    clips = {}  # source video -> its frames, tiled copies included, so that they share a fold
    for image, name in frames.items():
        clips.setdefault(original_name(name) if original_name(name) in names else name, []).append(image)
    if len(clips) < 2:
        raise SystemExit(f"cv needs at least two clips in {images_dir}")

    if imgsz is None:
        imgsz = long_side(images_dir)
        print(f"imgsz: {imgsz}")
    lengths = dict(lengths)
    settings = dict(
        dataset_yaml=str(dataset_yaml), model=str(model.absolute()),
        pretrained=str(pretrained.absolute()) if pretrained else None,
        epochs=epochs, imgsz=imgsz, batch=batch, scale=scale, seed=seed, device=device,
        dfov=dfov, lengths=lengths,
    )

    run_dir = new_run_dir(out_dir, dataset_yaml)
    folds, weights = {}, {}
    for number, clip in enumerate(clips, 1):
        print(f"fold {number}/{len(clips)}: held out {clip}")
        fold_dir = run_dir / "folds" / clip
        fold_yaml, held_out = _make_fold(fold_dir / "dataset", dataset_yaml.parent, clips, clip, config["names"])
        last = _train_last(fold_yaml, fold_dir, settings)
        weights[clip] = str(last)
        matched = match_images(YOLO(last), held_out, config["names"], dfov, lengths, imgsz=imgsz, device=device)
        folds[clip] = held_out, matched

    truths, preds, conf = pooled_threshold([matched for _, matched in folds.values()])
    for clip, (held_out, matched) in folds.items():
        save_table(run_dir / "folds" / clip / "distance_metrics.csv", *matched, conf, held_out)
    pooled = run_dir / "pooled_metrics.csv"
    save_table(pooled, truths, preds, conf, [image for held_out, _ in folds.values() for image in held_out])

    result = run_dir / "cv.json"
    result.write_text(json.dumps({"conf": conf, "settings": settings, "weights": weights}, indent=2) + "\n")
    print(f"{pooled.read_text()}confidence {conf:.3f}, chosen on the pooled held-out clips\nresults: {result}")


def final(cv: Path, device: str) -> None:
    """Train on every train clip with the `cv` settings, then evaluate test at the `cv` threshold."""
    saved = json.loads(cv.read_text())
    settings = {**saved["settings"], "device": device}
    dataset_yaml = Path(settings["dataset_yaml"])
    config = yaml.safe_load(dataset_yaml.read_text())
    if "test" not in config:
        raise SystemExit(f"no test split in {dataset_yaml}")

    run_dir = cv.absolute().parent / f"final-{datetime.now(UTC):%Y%m%d%H%M%SZ}"
    last = _train_last(dataset_yaml, run_dir, settings)

    common = dict(
        data=str(dataset_yaml), project=str(run_dir), single_cls=True,
        **{key: settings[key] for key in ("imgsz", "batch", "device")},
    )
    evaluate_splits(
        last, config, run_dir, common, settings["dfov"], settings["lengths"], saved["conf"], splits=("test",)
    )
    print(f"weights: {last}\nresults: {run_dir}")
