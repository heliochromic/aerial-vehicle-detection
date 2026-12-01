"""Structured pruning of a trained detector down to a parameter budget."""

from pathlib import Path

import torch
import torch_pruning as tp
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.nn.modules.block import C2f


def _count(module: torch.nn.Module) -> int:
    """Number of parameters in a module."""
    return sum(p.numel() for p in module.parameters())


def prune(weights: Path, out: Path, max_params: int, keep: list[int]) -> None:
    """Remove the weakest channels network-wide and save the smaller model."""
    model = YOLO(weights).model.float().cpu().eval().requires_grad_(True)
    head = model.model[-1]
    ignored = [branch[-1] for branch in (*head.cv2, *head.cv3)] + [head.dfl] + [model.model[i] for i in keep]
    ignored += [m.cv1.conv for m in model.modules() if isinstance(m, C2f)]
    example = torch.zeros(1, 3, 640, 640)
    before = [_count(layer) for layer in model.model]

    steps = 200
    pruner = tp.pruner.BasePruner(
        model,
        example,
        importance=tp.importance.LAMPImportance(p=2),
        global_pruning=True,
        pruning_ratio=0.9,
        max_pruning_ratio=0.9,
        iterative_steps=steps,
        ignored_layers=ignored,
        round_to=8,
    )
    with tqdm(total=max(sum(before) - max_params, 0), desc="pruning", unit="param", unit_scale=True) as bar:
        for _ in range(steps):
            count = _count(model)
            if count < max_params:
                break
            pruner.step()
            bar.update(min(count - _count(model), bar.total - bar.n))

    for i, (layer, old) in enumerate(zip(model.model, before)):
        if old:
            print(f"{i:>3} {type(layer).__name__:<8} {old:>9,} -> {_count(layer):>9,}  -{1 - _count(layer) / old:.0%}")
    print(f"total: {sum(before):,} -> {_count(model):,}")
    if _count(model) >= max_params:
        raise SystemExit(f"cannot get under {max_params:,} parameters, nothing saved")

    with torch.no_grad():
        model(example)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    checkpoint.update(model=model, ema=None, optimizer=None)
    torch.save(checkpoint, out)
    print(f"saved: {out}")
