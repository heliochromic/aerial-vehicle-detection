"""Command line interface: `avd <command>`.

Every setting is a required argument: there are no paths or defaults in the code.
Modules are imported inside the handlers so that `avd --help` stays fast
and does not load torch or FiftyOne.
"""

import argparse
from pathlib import Path


def _frames(args: argparse.Namespace) -> None:
    from avd.frames import extract

    extract(**vars(args))


def _label(args: argparse.Namespace) -> None:
    from avd.labeling import label

    label(**vars(args))


def _view(args: argparse.Namespace) -> None:
    from avd.viewer import view

    view(**vars(args))


def _train(args: argparse.Namespace) -> None:
    from avd.model.train import train

    train(**vars(args))


def _predict(args: argparse.Namespace) -> None:
    from avd.model.predict import predict

    predict(**vars(args))


def _eval(args: argparse.Namespace) -> None:
    from avd.eval.metrics import evaluate

    evaluate(**vars(args))


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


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
            command.add_argument(flag, required=True, **kwargs)

        return arg

    arg = add("frames", _frames, "extract frames from all videos in a folder")
    arg("--video-dir", type=Path, help="folder with videos")
    arg("--imgs-dir", type=Path, help="folder to save the frames")
    arg("--stride", type=_positive_int, help="keep every N-th frame")

    arg = add("label", _label, "auto-label frames with Grounding DINO")
    arg("--dataset-dir", type=Path)
    arg("--split")
    arg("--model", help="Grounding DINO model id or path")
    arg("--prompt", help="text prompt, e.g. 'car. truck. bus.'")
    arg("--box-threshold", type=float)
    arg("--text-threshold", type=float)

    arg = add("view", _view, "review the dataset in FiftyOne")
    arg("--dataset-dir", type=Path)
    arg("--split")
    arg("--port", type=_positive_int)

    arg = add("train", _train, "train the detector")
    arg("--data", type=Path, help="Ultralytics dataset YAML")
    arg("--model", type=Path, help="model YAML or weights")
    arg("--epochs", type=_positive_int)
    arg("--imgsz", type=_positive_int)
    arg("--batch", type=_positive_int)
    arg("--device", help="e.g. cpu, mps, 0")
    arg("--out-dir", type=Path)

    arg = add("predict", _predict, "run the detector on a video")
    arg("--source", type=Path, help="input video")
    arg("--weights", type=Path)
    arg("--conf", type=float, help="confidence threshold")
    arg("--out", type=Path, help="output video")

    arg = add("eval", _eval, "compute metrics by distance band")
    arg("--dataset-dir", type=Path)
    arg("--split")
    arg("--weights", type=Path)
    arg("--conf", type=float, help="confidence threshold")
    arg("--hfov", type=float, help="camera horizontal FOV, degrees")
    arg("--car-length", type=float, help="reference car length, metres")
    arg("--bands", type=float, nargs="+", help="band edges in metres, e.g. 0 200 400")

    return parser


def main() -> None:
    args = vars(build_parser().parse_args())
    handler, parser = args.pop("handler"), args.pop("parser")

    if "split" in args:
        _check_split(parser, args["dataset_dir"] / "images", args["split"])

    handler(argparse.Namespace(**args))
