"""Data audit, paired masks, causal fill, scaling, and simple baselines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .protocol import HORIZON, INPUT_LENGTH, SPLITS, validate_origin


@dataclass(frozen=True)
class TrainScaler:
    mean: float
    std: float
    fit_start: int = 0
    fit_end: int = 8640

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.std + self.mean

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def load_station_csv(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load OT and return a source audit; reject malformed hourly series."""
    path = Path(path)
    frame = pd.read_csv(path)
    required = {"date", "OT"}
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} missing required columns: {missing_columns}")
    dates = pd.to_datetime(frame["date"], errors="raise")
    values = pd.to_numeric(frame["OT"], errors="raise").to_numpy(dtype=np.float64)
    if len(values) != 17420:
        raise ValueError(f"{path} has {len(values)} rows; protocol expects 17420")
    if not np.isfinite(values).all():
        raise ValueError(f"{path} OT contains NaN or infinite values")
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"{path} timestamps must be unique and increasing")
    if not (dates.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{path} timestamps are not consecutive hourly samples")
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    audit = {
        "path": str(path.resolve()),
        "sha256": sha256,
        "rows": int(len(frame)),
        "columns": [str(c) for c in frame.columns],
        "first_timestamp": dates.iloc[0].isoformat(),
        "last_timestamp": dates.iloc[-1].isoformat(),
        "hourly_unique_increasing": True,
        "ot_finite": True,
    }
    return values, audit


def fit_train_scaler(raw: np.ndarray) -> TrainScaler:
    """Fit global OT statistics from raw rows [0,8640) only."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1 or len(raw) < 8640:
        raise ValueError("raw must be a 1-D series with at least 8640 rows")
    train = raw[:8640]
    if not np.isfinite(train).all():
        raise ValueError("training rows contain non-finite OT values")
    mean = float(train.mean())
    std = float(train.std(ddof=0))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("training standard deviation must be finite and positive")
    return TrainScaler(mean, std)


def deterministic_mask(
    station: str,
    origin: int,
    kind: str,
    k: int = 0,
    mask_seed: int | None = None,
) -> np.ndarray:
    """Return a 336-element bool mask (True means hidden).

    Random masks are stable across Python versions and paired across all models
    because their RNG seed depends only on station, origin, k, and mask_seed.
    """
    mask = np.zeros(INPUT_LENGTH, dtype=bool)
    if kind == "clean":
        if k not in (0,):
            raise ValueError("clean mask requires k=0")
        return mask
    if k not in (24, 96):
        raise ValueError("evaluation k must be 24 or 96")
    if kind == "random":
        if mask_seed is None:
            raise ValueError("random mask requires mask_seed")
        payload = json.dumps([station, int(origin), int(k), int(mask_seed)], separators=(",", ":"))
        seed = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        mask[rng.choice(312, size=k, replace=False)] = True
    elif kind == "internal":
        mask[INPUT_LENGTH - 24 - k : INPUT_LENGTH - 24] = True
    elif kind == "tail":
        mask[INPUT_LENGTH - k :] = True
    else:
        raise ValueError("kind must be clean, random, internal, or tail")
    if int(mask.sum()) != k:
        raise AssertionError("mask construction did not hide exactly k points")
    if kind in ("random", "internal") and mask[-24:].any():
        raise AssertionError(f"{kind} mask must preserve the latest 24 hours")
    return mask


def forward_fill(window: np.ndarray, missing_mask: np.ndarray, fallback_mean: float) -> np.ndarray:
    """Causally fill a masked window; use train mean only before first visible value."""
    window = np.asarray(window, dtype=np.float64)
    missing_mask = np.asarray(missing_mask, dtype=bool)
    if window.shape != (INPUT_LENGTH,) or missing_mask.shape != (INPUT_LENGTH,):
        raise ValueError(f"window and mask must both have shape ({INPUT_LENGTH},)")
    if not np.isfinite(fallback_mean):
        raise ValueError("fallback_mean must be finite")
    out = np.empty_like(window)
    last = float(fallback_mean)
    for i, value in enumerate(window):
        if not missing_mask[i]:
            if not np.isfinite(value):
                raise ValueError(f"visible input at index {i} is not finite")
            last = float(value)
        out[i] = last
    return out


def prepare_window(
    raw: np.ndarray,
    origin: int,
    split: str,
    station: str,
    mask_kind: str,
    k: int,
    scaler: TrainScaler,
    mask_seed: int | None = None,
) -> dict[str, np.ndarray | int | str | None]:
    """Build one leakage-safe model sample with [time,channel] arrays."""
    raw = np.asarray(raw, dtype=np.float64)
    validate_origin(origin, split, len(raw))
    x_raw = raw[origin - INPUT_LENGTH : origin].copy()
    y_raw = raw[origin : origin + HORIZON].copy()
    if x_raw.shape != (INPUT_LENGTH,) or y_raw.shape != (HORIZON,):
        raise AssertionError("unexpected window or target shape")
    mask = deterministic_mask(station, origin, mask_kind, k, mask_seed)
    filled = forward_fill(x_raw, mask, scaler.mean)
    x = scaler.transform(filled).astype(np.float32)[:, None]
    y = scaler.transform(y_raw).astype(np.float32)[:, None]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("prepared sample contains non-finite values")
    return {
        "x": x,
        "y": y,
        "target_raw": y_raw.astype(np.float32)[:, None],
        "mask": mask,
        "origin": int(origin),
        "station": station,
        "mask_kind": mask_kind,
        "k": int(k),
        "mask_seed": None if mask_seed is None else int(mask_seed),
    }


def last_observed_baseline(window: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
    """Repeat the last genuinely visible value for the forecast horizon."""
    window = np.asarray(window, dtype=np.float64)
    missing_mask = np.asarray(missing_mask, dtype=bool)
    if window.shape != (INPUT_LENGTH,) or missing_mask.shape != (INPUT_LENGTH,):
        raise ValueError(f"window and mask must both have shape ({INPUT_LENGTH},)")
    visible = np.flatnonzero(~missing_mask)
    if visible.size == 0:
        raise ValueError("last-observed baseline needs at least one visible value")
    return np.full(HORIZON, float(window[visible[-1]]), dtype=np.float64)


def seasonal_naive_baseline(window: np.ndarray, missing_mask: np.ndarray, origin: int) -> np.ndarray:
    """Repeat the latest fully visible, absolute-phase-aligned 24-hour block."""
    window = np.asarray(window, dtype=np.float64)
    missing_mask = np.asarray(missing_mask, dtype=bool)
    if window.shape != (INPUT_LENGTH,) or missing_mask.shape != (INPUT_LENGTH,):
        raise ValueError(f"window and mask must both have shape ({INPUT_LENGTH},)")
    # Search every possible start so the latest complete observed 24-hour
    # period is used, then project it to the forecast's absolute hour phase.
    latest_start = None
    for start in range(INPUT_LENGTH - 24, -1, -1):
        if not missing_mask[start : start + 24].any():
            latest_start = start
            break
    if latest_start is None:
        return last_observed_baseline(window, missing_mask)
    cycle = window[latest_start : latest_start + 24]
    # Offset into this source cycle that matches the absolute phase at origin.
    phase = (origin - (origin - INPUT_LENGTH + latest_start)) % 24
    cycle = np.roll(cycle, -phase)
    return np.resize(cycle, HORIZON).astype(np.float64)


def json_safe(value: Any) -> Any:
    """Normalize NumPy values and dataclasses before strict JSON serialization."""
    if hasattr(value, "__dataclass_fields__"):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value
