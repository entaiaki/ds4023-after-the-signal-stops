"""Efficient training-array preparation, augmentation, checkpointing, metrics."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn

from experiment.data import TrainScaler
from experiment.protocol import HORIZON, INPUT_LENGTH, make_origins


def prepare_training_arrays(raw: np.ndarray, scaler: TrainScaler) -> tuple[np.ndarray, np.ndarray]:
    """Pre-cache clean standardized train windows and labels as float32.

    Input mean-filling commutes with this global affine transform when missing
    entries use the scaler's raw training mean (standardized fallback is zero).
    PatchTST's per-window RevIN remains inside the official model and therefore
    is applied only after this masking/fill/standardization pipeline.
    """
    raw = np.asarray(raw, dtype=np.float64)
    origins = make_origins("train")
    starts = np.fromiter((t - INPUT_LENGTH for t in origins), dtype=np.int64)
    x = np.stack([raw[start : start + INPUT_LENGTH] for start in starts])
    targets = np.stack([raw[t : t + HORIZON] for t in origins])
    x = scaler.transform(x).astype(np.float32)[..., None]
    y = scaler.transform(targets).astype(np.float32)[..., None]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training arrays contain non-finite values")
    return x, y


def augment_batch(
    x_standardized: np.ndarray,
    recipe: str,
    rng: np.random.Generator,
    probability: float = 0.5,
    missing_count: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply independent per-window DLinear augmentation and causal fill.

    Random masks draw 48 unique points uniformly from [0,312) using random
    rankings; the latest 24 hours are protected. Standardized train mean is 0,
    so leading masked points use 0 exactly as raw-space filling would.
    Returns (filled windows, bool missing mask).
    """
    x = np.asarray(x_standardized, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (INPUT_LENGTH, 1):
        raise ValueError("x_standardized must have shape [batch,336,1]")
    if recipe not in {"clean", "random48", "tail48"}:
        raise ValueError("recipe must be clean, random48, or tail48")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    masks = np.zeros(x.shape[:2], dtype=bool)
    if recipe == "clean" or probability == 0:
        return x.copy(), masks
    selected = rng.random(x.shape[0]) < probability
    rows = np.flatnonzero(selected)
    if recipe == "tail48":
        masks[rows, INPUT_LENGTH - missing_count :] = True
    elif rows.size:
        # Every row has an independent uniform ranking over the allowed 312.
        rankings = rng.random((rows.size, INPUT_LENGTH - 24))
        chosen = np.argpartition(rankings, missing_count - 1, axis=1)[:, :missing_count]
        masks[rows[:, None], chosen] = True

    # Prefix maximum gives the latest visible index at each position. Entries
    # before the first visible sample use standardized training mean (zero).
    indices = np.arange(INPUT_LENGTH, dtype=np.int16)[None, :]
    last_visible = np.maximum.accumulate(np.where(~masks, indices, -1), axis=1)
    gather_indices = np.maximum(last_visible, 0)
    filled = np.take_along_axis(x[:, :, 0], gather_indices, axis=1).copy()
    filled[last_visible < 0] = 0.0
    return filled[:, :, None], masks


def masked_standardized(raw_values: np.ndarray, masks: np.ndarray, scaler: TrainScaler) -> np.ndarray:
    """Reference implementation of raw-space fill then standardization."""
    raw_values = np.asarray(raw_values, dtype=np.float64)
    masks = np.asarray(masks, dtype=bool)
    if raw_values.shape != masks.shape or raw_values.shape[-1] != INPUT_LENGTH:
        raise ValueError("raw_values and masks must share [...,336] shape")
    flattened = raw_values.reshape(-1, INPUT_LENGTH)
    flat_masks = masks.reshape(-1, INPUT_LENGTH)
    result = np.empty_like(flattened)
    for i, (row, mask) in enumerate(zip(flattened, flat_masks)):
        last = scaler.mean
        for j in range(INPUT_LENGTH):
            if not mask[j]:
                last = float(row[j])
            result[i, j] = last
    return scaler.transform(result.reshape(raw_values.shape)).astype(np.float32)


def aggregate_origin_errors(loss_cube: np.ndarray, seeds: list[int] | tuple[int, ...]) -> dict[str, object]:
    """Aggregate precomputed nonnegative point losses: mask/horizon→origin→seed.

    loss_cube is [seed, origin, mask, horizon] and contains already-computed
    per-point MSE or MAE losses. Random masks are averaged as repeated masks
    within each origin, never treated as independent origins or seeds.
    """
    losses = np.asarray(loss_cube, dtype=np.float64)
    if losses.ndim != 4:
        raise ValueError("loss_cube must have shape [seed,origin,mask,horizon]")
    if any(size == 0 for size in losses.shape):
        raise ValueError("loss_cube dimensions must all be nonempty")
    if losses.shape[0] != len(seeds):
        raise ValueError("seed labels must match the seed dimension")
    if not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("loss_cube must contain finite, nonnegative per-point losses")
    per_seed_origin = losses.mean(axis=(2, 3))
    per_seed = per_seed_origin.mean(axis=1)
    return {
        "seeds": [int(s) for s in seeds],
        "per_seed_origin": per_seed_origin,
        "per_seed": per_seed,
        "mean": float(per_seed.mean()),
        "std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else float("nan"),
    }


def cloned_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return detached CPU snapshots; no tensor shares storage with live weights."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit_with_early_stopping(
    model: nn.Module,
    train_epoch: Callable[[int], float],
    validate_epoch: Callable[[int], float],
    max_epochs: int = 50,
    patience: int = 7,
    start_epoch: int = 0,
    best_state: dict[str, torch.Tensor] | None = None,
    best_epoch: int = 0,
    best_val_loss: float = float("inf"),
    epochs_since_improvement: int = 0,
    history: list[dict[str, float | int]] | None = None,
    on_epoch: Callable[[dict[str, float | int], dict[str, torch.Tensor] | None], None] | None = None,
) -> dict[str, object]:
    """Train through callbacks, snapshot improvements, and restore best weights.

    Callback on_epoch(row, improved_state) can persist a latest resumable state
    each epoch and a best checkpoint when improved_state is not None.
    """
    if max_epochs < 1 or patience < 1 or start_epoch < 0:
        raise ValueError("max_epochs/patience must be positive and start_epoch nonnegative")
    best = {k: v.detach().cpu().clone() for k, v in best_state.items()} if best_state else None
    rows = list(history or [])
    no_improve = int(epochs_since_improvement)
    epoch_range = range(start_epoch + 1, max_epochs + 1) if no_improve < patience else range(0)
    for epoch in epoch_range:
        train_loss = float(train_epoch(epoch))
        val_loss = float(validate_epoch(epoch))
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise ValueError(f"non-finite loss at epoch {epoch}")
        improved_state = None
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best = cloned_state_dict(model)
            improved_state = best
            no_improve = 0
        else:
            no_improve += 1
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        rows.append(row)
        if on_epoch is not None:
            on_epoch(row, improved_state)
        if no_improve >= patience:
            break
    if best is None:
        raise ValueError("no best checkpoint is available to restore")
    model.load_state_dict(best)
    return {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "epochs_completed": len(rows),
        "epochs_since_improvement": no_improve,
        "history": rows,
        "best_model_state": best,
        "model": model,
    }
