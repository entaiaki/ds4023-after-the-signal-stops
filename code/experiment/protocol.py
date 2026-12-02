"""Frozen experiment constants and split-aware origin construction."""

from __future__ import annotations

from dataclasses import dataclass

INPUT_LENGTH = 336
HORIZON = 96
TRAIN_END = 8640
VAL_END = 11520
TEST_END = 14400
STATIONS = ("ETTh1", "ETTh2")
MASK_SEEDS = (1001, 1002, 1003, 1004, 1005)
TRAIN_SEEDS = (11, 22, 33)
MISSING_COUNTS = (24, 96)


@dataclass(frozen=True)
class Split:
    name: str
    start: int
    end: int
    origin_step: int

    def origins(self) -> range:
        first = max(INPUT_LENGTH, self.start)
        last = self.end - HORIZON
        if last < first:
            return range(0)
        return range(first, last + 1, self.origin_step)


SPLITS = {
    "train": Split("train", 0, TRAIN_END, 1),
    "val": Split("val", TRAIN_END, VAL_END, 24),
    "test": Split("test", VAL_END, TEST_END, 24),
}


def make_origins(split: str) -> range:
    """Return origins whose complete target lies within the named split."""
    try:
        return SPLITS[split].origins()
    except KeyError as exc:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(SPLITS)}") from exc


def validate_origin(origin: int, split: str, n_rows: int | None = None) -> None:
    """Reject windows with negative history or targets crossing split bounds."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(SPLITS)}")
    bounds = SPLITS[split]
    if origin < INPUT_LENGTH:
        raise ValueError(f"origin {origin} has negative history start")
    if origin < bounds.start or origin + HORIZON > bounds.end:
        raise ValueError(
            f"origin {origin} target [{origin},{origin + HORIZON}) crosses {split} bounds "
            f"[{bounds.start},{bounds.end})"
        )
    if n_rows is not None and origin + HORIZON > n_rows:
        raise ValueError(f"target end {origin + HORIZON} exceeds {n_rows} rows")
