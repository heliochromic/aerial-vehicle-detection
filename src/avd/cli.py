"""Command line interface: `avd <command>`.

Settings are passed as arguments: there are no paths or defaults in the code.
Modules are imported inside the handlers so that `avd --help` stays fast
and does not load torch or FiftyOne.
"""

import argparse
from pathlib import Path


def _frames(args: argparse.Namespace) -> None:
    from avd.frames import extract

    extract(**vars(args))


def _tile(args: argparse.Namespace) -> None:
    from avd.tile import tile

    tile(**vars(args))


def _label(args: argparse.Namespace) -> None:
    kwargs = vars(args)
    labeler = kwargs.pop("labeler")
    if labeler == "grounding-dino":
        from avd.labelers.grounding_dino import label
    else:
        if labeler == "sam3":
            from avd.labelers.sam3 import label
        else:
            from avd.labelers.yolo import label

        del kwargs["text_threshold"]

    label(**kwargs)


def _convert(args: argparse.Namespace) -> None:
    from avd.converter import convert

    convert(**vars(args))


def _view(args: argparse.Namespace) -> None:
    from avd.viewer import view

    view(**vars(args))


def _train(args: argparse.Namespace) -> None:
    from avd.model.train import train

    train(**vars(args))


def _val(args: argparse.Namespace) -> None:
    from avd.model.val import val

    val(**vars(args))


def _cv(args: argparse.Namespace) -> None:
    from avd.model.cv import cross_validate

    cross_validate(**vars(args))


def _final(args: argparse.Namespace) -> None:
    from avd.model.cv import final

    final(**vars(args))


def _predict(args: argparse.Namespace) -> None:
    from avd.model.predict import predict

    predict(**vars(args))


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _length(value: str) -> tuple[str, float]:
    name, metres = value.split("=")
    return name, float(metres)


def _distance_args(arg) -> None:
    arg("--dfov", type=float, help="camera diagonal FOV, degrees")
    arg("--lengths", type=_length, nargs="+", help="real length of every class in metres, e.g. car=4.5")


def _check_split(parser: argparse.ArgumentParser, root: Path, split: str) -> None:
    """A split is any subfolder of `root`."""
    splits = sorted(p.name for p in root.glob("*") if p.is_dir())
    if split not in splits:
        found = ", ".join(splits) or "none"
        parser.error(f"no split '{split}' in {root}/ (found: {found})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avd", description="Aerial vehicle detection")
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, handler, help):
        command = commands.add_parser(name, help=help, description=help)
        command.set_defaults(handler=handler, parser=command)

        def arg(flag, **kwargs):
            kwargs.setdefault("required", True)
            command.add_argument(flag, **kwargs)

        return arg

    arg = add("frames", _frames, "extract frames from all videos in a folder")
    arg("--video-dir", type=Path, help="folder with videos")
    arg("--imgs-dir", type=Path, help="folder to save the frames")
    arg("--stride", type=_positive_int, help="keep every N-th frame")

    arg = add("tile", _tile, "save a 2x2 tiled copy of a video next to it, at the same resolution")
    arg("--video", type=Path, help="video file")

    arg = add("label", _label, "auto-label frames with Grounding DINO, SAM 3 or YOLO")
    arg("--labeler", choices=["grounding-dino", "sam3", "yolo"])
    arg("--imgs-dir", type=Path, help="folder with one subfolder of frames per split")
    arg("--datasets-dir", type=Path, help="folder where datasets are created")
    arg("--name", required=False, help="dataset name; UTC time like 20260131235959Z if omitted")
    arg("--splits", nargs="+", help="one or more splits, e.g. train test")
    arg("--model", help="model id or path, e.g. facebook/sam3")
    arg("--prompt", help="what to detect, e.g. 'car. truck. bus. motorcycle.'")
    arg("--box-threshold", type=float, help="minimum detection score")
    arg("--text-threshold", type=float, required=False, help="only for grounding-dino")
    arg("--sahi", action="store_true", required=False, help="sliced inference for small objects")
    arg("--slice-width", type=_positive_int, required=False, help="tile width in pixels, with --sahi")
    arg("--slice-height", type=_positive_int, required=False, help="tile height in pixels, with --sahi")
    arg("--overlap", type=float, required=False, help="tile overlap ratio, e.g. 0.2, with --sahi")
    arg("--debug", action="store_true", required=False, help="add confidence as a 6th label column")

    arg = add(
        "convert",
        _convert,
        "convert a debug dataset into a regular one without confidence, filtered by confidence",
    )
    arg("--dataset-dir", type=Path, help="dataset created with --debug")
    arg("--out-dir", type=Path, help="new dataset folder, must not exist")
    arg("--min-confidence", type=float, help="drop boxes below this score")
    arg("--step", type=_positive_int, help="keep every N-th frame, 1 keeps all")
    arg("--single-class", action="store_true", required=False, help="merge all classes into `vehicle`")
    arg("--val", required=False, help="train frames whose name starts with this become the val split")

    arg = add("view", _view, "review the dataset in FiftyOne")
    arg("--dataset-dir", type=Path)
    arg("--splits", nargs="+", help="one or more splits, e.g. train test")
    arg("--port", type=_positive_int, default=8080, required=False)

    arg = add("train", _train, "train the detector")
    arg("--dataset-yaml", type=Path, help="dataset.yaml of a dataset without confidence")
    arg("--model", type=Path, help="model YAML or weights")
    arg("--pretrained", type=Path, required=False, help="weights to start from, e.g. COCO yolo11n.pt")
    arg("--epochs", type=_positive_int)
    arg("--imgsz", type=_positive_int, required=False, help="longest side of the train frames if omitted")
    arg("--batch", type=_positive_int)
    arg("--scale", type=float, nargs=2, metavar=("MIN", "MAX"), help="random resize range, 1 keeps the size at imgsz")
    arg("--device", help="e.g. cpu, mps, 0")
    arg("--out-dir", type=Path)
    _distance_args(arg)

    arg = add("val", _val, "evaluate weights on val and test without training")
    arg("--dataset-yaml", type=Path, help="dataset.yaml of a dataset without confidence")
    arg("--weights", type=Path, help="trained .pt")
    arg("--imgsz", type=_positive_int, required=False, help="longest side of the train frames if omitted")
    arg("--batch", type=_positive_int)
    arg("--device", help="e.g. cpu, mps, 0")
    arg("--out-dir", type=Path)
    arg("--conf", type=float, required=False, help="fixed confidence threshold; chosen on val if omitted")
    _distance_args(arg)

    arg = add("cv", _cv, "leave-one-clip-out: score settings and choose the confidence threshold")
    arg("--dataset-yaml", type=Path, help="dataset with every training clip in train and no separate val")
    arg("--model", type=Path, help="model YAML")
    arg("--pretrained", type=Path, required=False, help="weights to start from, e.g. COCO yolo11n.pt")
    arg("--epochs", type=_positive_int, help="every fold and the final model train exactly this long")
    arg("--imgsz", type=_positive_int, required=False, help="longest side of the train frames if omitted")
    arg("--batch", type=_positive_int)
    arg("--scale", type=float, nargs=2, metavar=("MIN", "MAX"), help="random resize range, 1 keeps the size at imgsz")
    arg("--seed", type=int)
    arg("--device", help="e.g. cpu, mps, 0")
    arg("--out-dir", type=Path)
    _distance_args(arg)

    arg = add("final", _final, "train on every clip with the cv settings, evaluate test at the cv threshold")
    arg("--cv", type=Path, help="cv.json written by `avd cv`")
    arg("--device", help="e.g. cpu, mps, 0")

    arg = add("predict", _predict, "run the detector on a video")
    arg("--source", type=Path, help="input video")
    arg("--weights", type=Path)
    arg("--conf", type=float, help="confidence threshold")
    arg("--out", type=Path, help="output video")

    return parser


def main() -> None:
    args = vars(build_parser().parse_args())
    handler, parser = args.pop("handler"), args.pop("parser")

    if "labeler" in args:
        if args["labeler"] != "grounding-dino" and args["text_threshold"] is not None:
            parser.error("--text-threshold is only for --labeler grounding-dino")
        if args["labeler"] == "grounding-dino" and args["text_threshold"] is None:
            parser.error("--text-threshold is required with --labeler grounding-dino")

    if "scale" in args and not 0 < args["scale"][0] <= args["scale"][1]:
        parser.error("--scale requires 0 < MIN <= MAX")

    if args.get("sahi"):
        if any(args[key] is None for key in ("slice_width", "slice_height", "overlap")):
            parser.error("--sahi requires --slice-width, --slice-height and --overlap")
        if not 0 <= args["overlap"] < 1:
            parser.error("--overlap must be in [0, 1)")

    if "splits" in args:
        # `label` creates the dataset, so its splits come from the frames folder
        root = args["imgs_dir"] if "imgs_dir" in args else args["dataset_dir"] / "images"
        for split in args["splits"]:
            _check_split(parser, root, split)

    handler(argparse.Namespace(**args))
