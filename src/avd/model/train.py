"""Training with Ultralytics.

All classes of the dataset are trained and evaluated as one: `vehicle`.
Results go to `<out_dir>/<dataset>/<UTC time>/{train,val,test}`.
"""

from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from avd.model.val import evaluate_splits, long_side, new_run_dir


class _PrunedTrainer(DetectionTrainer):
    """Trainer that fine-tunes the loaded model instead of rebuilding it from its YAML."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Return the pruned model with its own layer widths and weights."""
        return weights.float()


def _name_vehicle(trainer) -> None:
    """`single_cls` names the class `item`; rename it before it is saved into the weights."""
    names = {0: "vehicle"}
    trainer.data["names"] = trainer.model.names = trainer.ema.ema.names = names


def train(
    dataset_yaml: Path,
    model: Path,
    pretrained: Path | None,
    epochs: int,
    imgsz: int | None,
    batch: int,
    scale: list[float],
    device: str,
    out_dir: Path,
    pruned: bool,
    dfov: float,
    lengths: list[tuple[str, float]],
) -> None:
    dataset_yaml = dataset_yaml.absolute()
    config = yaml.safe_load(dataset_yaml.read_text())
    if imgsz is None:
        imgsz = long_side(dataset_yaml.parent / config["train"])
        print(f"imgsz: {imgsz}")

    run_dir = new_run_dir(out_dir, dataset_yaml)
    common = dict(
        data=str(dataset_yaml), imgsz=imgsz, batch=batch, device=device, project=str(run_dir), single_cls=True
    )

    detector = YOLO(model)
    detector.add_callback("on_pretrain_routine_end", _name_vehicle)

    transfer = {"pretrained": str(pretrained)} if pretrained else {}
    detector.train(
        trainer=_PrunedTrainer if pruned else None,
        epochs=epochs,
        scale=tuple(scale),
        name="train",
        **transfer,
        **common,
    )

    trainer = detector.trainer
    weights = trainer.last if config["val"] == config["train"] else trainer.best
    evaluate_splits(weights, config, run_dir, common, dfov, dict(lengths))
    print(f"weights: {weights}\nresults: {run_dir}")
