"""Analyze frozen test evaluations without fitting models or changing predictions.

The script is intentionally post-processing only. It expects the pre-registered
analysis plan, completed test evaluation folders, and the training run artifacts
referenced by each learned-model evaluation summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PLAN = PROJECT_DIR / "evidence" / "analysis-plan.json"
DEFAULT_EVALUATIONS = PROJECT_DIR / "evaluation" / "test"
DEFAULT_ANALYSIS = PROJECT_DIR / "analysis"
DEFAULT_DATA = PROJECT_DIR / "data"
STATIONS = ("ETTh1", "ETTh2")
SEEDS = (11, 22, 33)
CONDITIONS = (
    "clean",
    "random_k24_mean5_loss",
    "random_k96_mean5_loss",
    "internal_k24",
    "internal_k96",
    "tail_k24",
    "tail_k96",
)
METHODS = (
    "last",
    "seasonal",
    "dlinear_clean",
    "dlinear_random48",
    "dlinear_tail48",
    "patchtst_clean",
)
LEARNED_RECIPES = {
    ("dlinear", "clean"): "dlinear_clean",
    ("dlinear", "random48"): "dlinear_random48",
    ("dlinear", "tail48"): "dlinear_tail48",
    ("patchtst", "clean"): "patchtst_clean",
}
CONDITION_LABELS = {
    "clean": "Clean",
    "random_k24_mean5_loss": "Random 24 (5 masks)",
    "random_k96_mean5_loss": "Random 96 (5 masks)",
    "internal_k24": "Internal 24",
    "internal_k96": "Internal 96",
    "tail_k24": "Tail 24",
    "tail_k96": "Tail 96",
}
METHOD_LABELS = {
    "last": "Last observed",
    "seasonal": "Seasonal naive",
    "dlinear_clean": "DLinear clean",
    "dlinear_random48": "DLinear random48",
    "dlinear_tail48": "DLinear tail48",
    "patchtst_clean": "PatchTST clean",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def expected_origins() -> np.ndarray:
    return 11520 + 24 * np.arange(117, dtype=np.int64)


def method_from_training(training: dict[str, Any]) -> str:
    key = (str(training.get("model")), str(training.get("recipe")))
    try:
        return LEARNED_RECIPES[key]
    except KeyError as exc:
        raise ValueError(f"unexpected learned run identity {key}") from exc


def read_metrics(path: Path, station: str, method: str, seed: int | None) -> dict[str, dict[int, dict[str, float]]]:
    frame = pd.read_csv(path)
    needed = {"origin", "condition", "mse_standardized", "mae_raw"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"{path} lacks metric columns {sorted(needed - set(frame.columns))}")
    result: dict[str, dict[int, dict[str, float]]] = {}
    for condition in CONDITIONS:
        selected = frame.loc[frame["condition"] == condition]
        origins = selected["origin"].astype(int).to_numpy()
        if len(origins) != 117 or len(np.unique(origins)) != 117 or not np.array_equal(np.sort(origins), expected_origins()):
            raise ValueError(f"{path}: condition {condition} must have exactly the 117 frozen test origins")
        per_origin: dict[int, dict[str, float]] = {}
        for row in selected.itertuples(index=False):
            mse = float(row.mse_standardized)
            mae = float(row.mae_raw)
            if not math.isfinite(mse) or not math.isfinite(mae) or mse < 0 or mae < 0:
                raise ValueError(f"{path}: non-finite or negative metric for {condition} origin {row.origin}")
            per_origin[int(row.origin)] = {"mse_standardized": mse, "mae_raw": mae}
        result[condition] = per_origin
    return result


def resolve_eval_artifacts(eval_dir: Path, summary: dict[str, Any], runs_dir: Path) -> dict[str, Path]:
    """Resolve relocated eval/training artifacts from this project copy first."""
    metrics = eval_dir / "per_origin_metrics.csv"
    predictions = eval_dir / "predictions.npz"
    if not metrics.is_file():
        stored = Path(summary.get("metrics_file", ""))
        if stored.is_file():
            metrics = stored
    if not predictions.is_file():
        stored = Path(summary.get("prediction_file", ""))
        if stored.is_file():
            predictions = stored
    if not metrics.is_file() or not predictions.is_file():
        raise FileNotFoundError(f"evaluation files not found next to {eval_dir}; expected per_origin_metrics.csv and predictions.npz")

    checkpoint_meta = Path(summary.get("checkpoint", ""))
    run_names = [eval_dir.name]
    if checkpoint_meta.parent.name and checkpoint_meta.parent.name not in run_names:
        run_names.append(checkpoint_meta.parent.name)
    training_dir = None
    for run_name in run_names:
        candidate = runs_dir / run_name
        if (candidate / "summary.json").is_file() and (candidate / "epoch_metrics.jsonl").is_file():
            training_dir = candidate
            break
    if training_dir is None:
        raise FileNotFoundError(
            f"training artifacts for {eval_dir.name} not found under {runs_dir}; "
            "pass the current copy's formal run directory with --runs-dir"
        )
    checkpoint = training_dir / "checkpoint_best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"current formal checkpoint is missing: {checkpoint}")
    return {
        "metrics": metrics,
        "predictions": predictions,
        "training_dir": training_dir,
        "training_summary": training_dir / "summary.json",
        "epoch_log": training_dir / "epoch_metrics.jsonl",
        "checkpoint": checkpoint,
    }


def discover_evaluations(eval_root: Path, runs_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if not eval_root.is_dir():
        raise FileNotFoundError(f"test evaluation directory does not exist: {eval_root}")
    summaries = sorted(eval_root.rglob("evaluation_summary.json"))
    if len(summaries) != 28:
        raise ValueError(f"expected 28 completed test evaluations (24 learned + 4 baselines), found {len(summaries)}")
    records: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    seen: set[tuple[str, str, int | None]] = set()
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        station = str(summary.get("station"))
        model = str(summary.get("model"))
        if station not in STATIONS or summary.get("split") != "test" or summary.get("test_access") is not True:
            raise ValueError(f"evaluation summary is not an accepted test result: {summary_path}")
        if summary.get("origin_count") != 117 or set(summary.get("logical_conditions_7", {})) != set(CONDITIONS):
            raise ValueError(f"evaluation summary logical-condition/origin schema mismatch: {summary_path}")
        artifacts = resolve_eval_artifacts(summary_path.parent, summary, runs_dir) if model not in {"last", "seasonal"} else {
            "metrics": summary_path.parent / "per_origin_metrics.csv",
            "predictions": summary_path.parent / "predictions.npz",
        }
        metrics_path = artifacts["metrics"]
        prediction_path = artifacts["predictions"]
        if not metrics_path.is_file() or not prediction_path.is_file():
            raise FileNotFoundError(f"evaluation output missing beside {summary_path}")
        if model in {"last", "seasonal"}:
            method = model
            seed = None
            training = None
            if summary.get("checkpoint") is not None:
                raise ValueError(f"baseline unexpectedly references a checkpoint: {summary_path}")
        else:
            checkpoint_path = artifacts["checkpoint"]
            training_summary_path = artifacts["training_summary"]
            epoch_log_path = artifacts["epoch_log"]
            training = json.loads(training_summary_path.read_text(encoding="utf-8"))
            if training.get("run_kind") != "formal" or training.get("test_access") is not False:
                raise ValueError(f"learned test evaluation must reference a formal train-only run: {checkpoint_path}")
            if training.get("station") != station or training.get("model") != model:
                raise ValueError(f"training/evaluation station or model mismatch: {summary_path}")
            if summary.get("checkpoint_best_epoch") != training.get("best_epoch"):
                raise ValueError(f"evaluation checkpoint epoch does not match training summary: {summary_path}")
            if summary.get("checkpoint_sha256") != sha256_file(checkpoint_path):
                raise ValueError(f"current-copy checkpoint hash differs from evaluation result: {checkpoint_path}")
            method = method_from_training(training)
            seed = int(training["seed"])
            if seed not in SEEDS:
                raise ValueError(f"unexpected formal training seed {seed} in {training_summary_path}")
            source_hashes[str(training_summary_path.resolve())] = sha256_file(training_summary_path)
            source_hashes[str(epoch_log_path.resolve())] = sha256_file(epoch_log_path)
            source_hashes[str(checkpoint_path.resolve())] = sha256_file(checkpoint_path)
        key = (station, method, seed)
        if key in seen:
            raise ValueError(f"duplicate evaluation result for {key}")
        seen.add(key)
        per_origin = read_metrics(metrics_path, station, method, seed)
        record = {
            "station": station,
            "method": method,
            "model": model,
            "seed": seed,
            "evaluation_summary": summary,
            "summary_path": summary_path,
            "metrics_path": metrics_path,
            "prediction_path": prediction_path,
            "per_origin": per_origin,
            "training_summary": training,
            "training_summary_path": artifacts.get("training_summary"),
            "epoch_log_path": artifacts.get("epoch_log"),
        }
        records.append(record)
        for source_path in (summary_path, metrics_path, prediction_path):
            source_hashes[str(source_path.resolve())] = sha256_file(source_path)

    expected: set[tuple[str, str, int | None]] = set()
    for station in STATIONS:
        expected.update((station, method, seed) for method in LEARNED_RECIPES.values() for seed in SEEDS)
        expected.update((station, method, None) for method in ("last", "seasonal"))
    if seen != expected:
        missing = sorted(expected - seen, key=str)
        extra = sorted(seen - expected, key=str)
        raise ValueError(f"evaluation inventory mismatch; missing={missing}, extra={extra}")
    return records, source_hashes


def aggregate_main_metrics(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_per_seed: dict[str, Any] = {}
    for station in STATIONS:
        raw_per_seed[station] = {}
        station_records = [record for record in records if record["station"] == station]
        for method in METHODS:
            method_records = [record for record in station_records if record["method"] == method]
            seed_values: dict[int | None, dict[str, dict[str, float]]] = {}
            for record in method_records:
                seed = record["seed"]
                seed_values[seed] = {}
                for condition in CONDITIONS:
                    per_origin = record["per_origin"][condition]
                    ordered = [per_origin[int(origin)] for origin in expected_origins()]
                    seed_values[seed][condition] = {
                        "mse_standardized": float(np.mean([item["mse_standardized"] for item in ordered])),
                        "mae_raw": float(np.mean([item["mae_raw"] for item in ordered])),
                    }
                    key = "baseline" if seed is None else str(seed)
                    raw_per_seed[station].setdefault(method, {}).setdefault(key, {})[condition] = {
                        "origins": [int(origin) for origin in expected_origins()],
                        "mse_standardized": [item["mse_standardized"] for item in ordered],
                        "mae_raw": [item["mae_raw"] for item in ordered],
                    }
            expected_count = 1 if method in {"last", "seasonal"} else 3
            if len(seed_values) != expected_count:
                raise ValueError(f"{station} {method}: expected {expected_count} independent runs, found {len(seed_values)}")
            for condition in CONDITIONS:
                mse = np.asarray([value[condition]["mse_standardized"] for value in seed_values.values()], dtype=np.float64)
                mae = np.asarray([value[condition]["mae_raw"] for value in seed_values.values()], dtype=np.float64)
                rows.append({
                    "station": station,
                    "method": method,
                    "condition": condition,
                    "condition_label": CONDITION_LABELS[condition],
                    "mean_standardized_mse": float(mse.mean()),
                    "training_seed_sd_standardized_mse": float(mse.std(ddof=1)) if expected_count > 1 else None,
                    "mean_raw_mae": float(mae.mean()),
                    "training_seed_sd_raw_mae": float(mae.std(ddof=1)) if expected_count > 1 else None,
                    "training_seed_count": expected_count if expected_count > 1 else 0,
                    "origin_count": 117,
                })
    return rows, raw_per_seed


def aggregate_nonoverlap(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen = expected_origins()[::4]
    if len(chosen) != 30:
        raise AssertionError("nonoverlap origin selection should contain 30 starts")
    output: list[dict[str, Any]] = []
    for station in STATIONS:
        for method in METHODS:
            selected = [r for r in records if r["station"] == station and r["method"] == method]
            per_seed_metrics: list[tuple[int | None, str, float, float]] = []
            for record in selected:
                for condition in CONDITIONS:
                    values = [record["per_origin"][condition][int(origin)] for origin in chosen]
                    per_seed_metrics.append((
                        record["seed"],
                        condition,
                        float(np.mean([item["mse_standardized"] for item in values])),
                        float(np.mean([item["mae_raw"] for item in values])),
                    ))
            for condition in CONDITIONS:
                subset = [item for item in per_seed_metrics if item[1] == condition]
                mse = np.asarray([item[2] for item in subset], dtype=np.float64)
                mae = np.asarray([item[3] for item in subset], dtype=np.float64)
                output.append({
                    "station": station,
                    "method": method,
                    "condition": condition,
                    "mean_standardized_mse": float(mse.mean()),
                    "training_seed_sd_standardized_mse": float(mse.std(ddof=1)) if len(mse) > 1 else None,
                    "mean_raw_mae": float(mae.mean()),
                    "training_seed_sd_raw_mae": float(mae.std(ddof=1)) if len(mae) > 1 else None,
                    "seed_count": int(len(mse)) if len(mse) > 1 else 0,
                    "origin_count": int(len(chosen)),
                    "origins": chosen.tolist(),
                })
    return output


def circular_moving_block_bootstrap(
    paired_differences: np.ndarray,
    block_days: int,
    resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, np.ndarray]:
    values = np.asarray(paired_differences, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("paired_differences must be a finite nonempty origin vector")
    if block_days < 1 or block_days > len(values) or resamples < 1:
        raise ValueError("invalid block length or resample count")
    n = len(values)
    blocks = int(math.ceil(n / block_days))
    offsets = np.arange(block_days, dtype=np.int64)
    means = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        starts = rng.integers(0, n, size=blocks)
        indices = ((starts[:, None] + offsets[None, :]) % n).reshape(-1)[:n]
        means[i] = values[indices].mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high), means


def paired_augmentation_analysis(records: list[dict[str, Any]], plan: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spec = plan["conditional_bootstrap"]
    block_days = [int(v) for v in spec["block_days"]]
    primary = int(spec["primary_block_days"])
    draws = int(spec["resamples"])
    rng = np.random.default_rng(int(spec["rng_seed"]))
    results: list[dict[str, Any]] = []
    raw: dict[str, Any] = {}
    for station in STATIONS:
        raw[station] = {}
        for condition in ("clean", "tail_k96"):
            clean_by_seed = {
                int(r["seed"]): r["per_origin"][condition]
                for r in records
                if r["station"] == station and r["method"] == "dlinear_clean"
            }
            tail_by_seed = {
                int(r["seed"]): r["per_origin"][condition]
                for r in records
                if r["station"] == station and r["method"] == "dlinear_tail48"
            }
            if set(clean_by_seed) != set(SEEDS) or set(tail_by_seed) != set(SEEDS):
                raise ValueError(f"paired augmentation contrast lacks matched seeds for {station}/{condition}")
            raw[station][condition] = {}
            for metric in ("mse_standardized", "mae_raw"):
                seed_origin_diffs = []
                for seed in SEEDS:
                    seed_origin_diffs.append([
                        tail_by_seed[seed][int(origin)][metric] - clean_by_seed[seed][int(origin)][metric]
                        for origin in expected_origins()
                    ])
                per_origin = np.mean(np.asarray(seed_origin_diffs, dtype=np.float64), axis=0)
                raw[station][condition][metric] = {
                    "origins": expected_origins().tolist(),
                    "seed_averaged_paired_differences": per_origin.tolist(),
                }
                for block in block_days:
                    point, low, high, bootstrap_means = circular_moving_block_bootstrap(per_origin, block, draws, rng)
                    row = {
                        "station": station,
                        "metric": metric,
                        "condition": condition,
                        "contrast": "DLinear tail48-trained minus DLinear clean-trained",
                        "block_days": block,
                        "is_primary_block": block == primary,
                        "resamples": draws,
                        "rng_seed": int(spec["rng_seed"]),
                        "mean_paired_difference": point,
                        "ci_95_low": low,
                        "ci_95_high": high,
                        "origin_count": 117,
                    }
                    results.append(row)
                    raw[station][condition][metric][f"block_{block}"] = {
                        "point_estimate": point,
                        "ci_95": [low, high],
                        "bootstrap_means": bootstrap_means.tolist(),
                    }
    return results, raw


def load_prediction(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    with np.load(record["prediction_path"], allow_pickle=False) as archive:
        origins = archive["origins"].astype(np.int64)
        names = archive["condition_names"].astype(str).tolist()
        predictions = archive["predictions_raw"].astype(np.float64)
        masks = archive["masks"].astype(bool)
        target = archive["targets_raw"].astype(np.float64)
    if predictions.shape != (117, 15, 96) or masks.shape != (117, 15, 336) or target.shape != (117, 96):
        raise ValueError(f"unexpected NPZ shapes in {record['prediction_path']}")
    if not np.array_equal(origins, expected_origins()):
        raise ValueError(f"unexpected origins in {record['prediction_path']}")
    return origins, predictions, masks, names


def collect_training_cost(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        if record["training_summary"] is None:
            continue
        summary = record["training_summary"]
        epoch_rows = [json.loads(line) for line in record["epoch_log_path"].read_text(encoding="utf-8").splitlines() if line.strip()]
        if not epoch_rows:
            raise ValueError(f"empty epoch log: {record['epoch_log_path']}")
        if int(summary["epochs_completed"]) != len(epoch_rows):
            raise ValueError(f"epoch count disagrees with log: {record['epoch_log_path']}")
        rows.append({
            "station": record["station"],
            "method": record["method"],
            "seed": int(record["seed"]),
            "epochs_completed": int(summary["epochs_completed"]),
            "best_epoch": int(summary["best_epoch"]),
            "best_clean_val_mse": float(summary["best_val_loss"]),
            "epoch_seconds_total": float(summary.get("epoch_seconds_total", sum(float(row["epoch_seconds"]) for row in epoch_rows))),
            "run_wall_seconds": float(summary.get("run_wall_seconds", np.nan)),
            "logged_epoch_seconds_total": float(sum(float(row["epoch_seconds"]) for row in epoch_rows)),
        })
    if len(rows) != 24:
        raise ValueError(f"expected 24 learned training summaries, found {len(rows)}")
    return rows


def make_main_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True, constrained_layout=True)
    x = np.arange(len(CONDITIONS))
    for ax, station in zip(axes, STATIONS):
        for method in METHODS:
            selected = [r for r in rows if r["station"] == station and r["method"] == method]
            selected = sorted(selected, key=lambda r: CONDITIONS.index(r["condition"]))
            means = [r["mean_standardized_mse"] for r in selected]
            sd = [0.0 if r["training_seed_sd_standardized_mse"] is None else r["training_seed_sd_standardized_mse"] for r in selected]
            ax.errorbar(x, means, yerr=sd, marker="o", linewidth=1.5, capsize=2, label=METHOD_LABELS[method])
        ax.set_title(station)
        ax.set_xticks(x, [CONDITION_LABELS[c] for c in CONDITIONS], rotation=35, ha="right")
        ax.set_ylabel("Standardized MSE")
        ax.grid(axis="y", alpha=0.25)
    axes[-1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Test error by missingness condition (categorical x-axis; not a time series)")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_bootstrap_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    primary = [r for r in rows if r["metric"] == "mse_standardized" and r["is_primary_block"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, constrained_layout=True)
    x = np.arange(2)
    for ax, station in zip(axes, STATIONS):
        selected = [r for r in primary if r["station"] == station]
        selected = sorted(selected, key=lambda r: ("clean", "tail_k96").index(r["condition"]))
        means = np.asarray([r["mean_paired_difference"] for r in selected])
        lows = np.asarray([r["ci_95_low"] for r in selected])
        highs = np.asarray([r["ci_95_high"] for r in selected])
        ax.errorbar(x, means, yerr=np.vstack([means - lows, highs - means]), fmt="o", capsize=5, color="#a64646")
        ax.axhline(0.0, color="#333333", linewidth=1, linestyle="--")
        ax.set_xticks(x, ["Clean input", "Tail 96"])
        ax.set_title(station)
        ax.set_ylabel("Paired Δ standardized MSE\n(tail48-trained − clean-trained)")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("DLinear augmentation contrast (95% circular 7-day block CI)")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_training_cost_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    x = np.arange(len(METHODS))
    width = 0.36
    for site_index, station in enumerate(STATIONS):
        means_seconds, std_seconds, means_epochs, std_epochs = [], [], [], []
        for method in METHODS[2:]:
            values = [r for r in rows if r["station"] == station and r["method"] == method]
            seconds = np.asarray([r["epoch_seconds_total"] for r in values], dtype=np.float64)
            epochs = np.asarray([r["epochs_completed"] for r in values], dtype=np.float64)
            means_seconds.append(float(seconds.mean()))
            std_seconds.append(float(seconds.std(ddof=1)))
            means_epochs.append(float(epochs.mean()))
            std_epochs.append(float(epochs.std(ddof=1)))
        method_x = x[2:]
        axes[0].bar(method_x + (site_index - 0.5) * width, means_seconds, width, yerr=std_seconds, capsize=3, label=station)
        axes[1].bar(method_x + (site_index - 0.5) * width, means_epochs, width, yerr=std_epochs, capsize=3, label=station)
    labels = [METHOD_LABELS[m] for m in METHODS[2:]]
    for ax in axes:
        ax.set_xticks(x[2:], labels, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Sum of logged train + clean-validation epoch seconds")
    axes[0].set_title("Training time")
    axes[1].set_ylabel("Completed epochs")
    axes[1].set_title("Early-stopping duration")
    fig.suptitle("Formal training cost (mean ± sample SD across three seeds)")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_forecast_plot(
    records: list[dict[str, Any]],
    data_dir: Path,
    station: str,
    origins_to_plot: list[tuple[int, str]],
    output_path: Path,
) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        candidates = [r for r in records if r["station"] == station and r["method"] == method]
        if method in {"last", "seasonal"}:
            selected[method] = candidates[0]
        else:
            selected[method] = next(r for r in candidates if r["seed"] == 11)

    archive_by_method = {}
    for method, record in selected.items():
        o, predictions, masks, names = load_prediction(record)
        condition_index = names.index("tail_k96")
        archive_by_method[method] = {
            "origins": o,
            "predictions": predictions[:, condition_index, :],
            "masks": masks[:, condition_index, :],
            "target": None,
            "seed": record["seed"],
        }
        with np.load(record["prediction_path"], allow_pickle=False) as data:
            archive_by_method[method]["target"] = data["targets_raw"].astype(np.float64)

    frame = pd.read_csv(data_dir / f"{station}.csv")
    raw = pd.to_numeric(frame["OT"], errors="raise").to_numpy(dtype=np.float64)
    if len(origins_to_plot) != 1:
        raise ValueError("forecast plot helper creates one compact origin figure at a time")
    fig, axes = plt.subplots(1, 1, figsize=(9.5, 6), constrained_layout=False)
    selections: list[dict[str, Any]] = []
    for panel_index, (origin, selection_label) in enumerate(origins_to_plot):
        ax = axes
        relative = origin - 336
        row_index = (origin - 11520) // 24
        if row_index < 0 or row_index >= 117 or expected_origins()[row_index] != origin:
            raise ValueError(f"forecast illustration origin is outside frozen test origins: {origin}")
        window = raw[origin - 336 : origin]
        if len(window) != 336:
            raise ValueError("forecast illustration history slice has wrong length")
        # tail96 hides relative history indices [240,336), ending at origin.
        ax.axvspan(-96, 0, color="#d9d9d9", alpha=0.65, label="masked tail96 input")
        input_x = np.arange(-336, 0)
        ax.plot(input_x[:240], window[:240], color="#333333", linewidth=1.2, label="visible input")
        ax.axvline(0, color="#111111", linestyle="--", linewidth=1)
        last_x = -97
        ax.scatter([last_x], [window[239]], color="#111111", marker="o", s=28, zorder=5, label="last observed")
        future_x = np.arange(96)
        actual = raw[origin : origin + 96]
        ax.plot(future_x, actual, color="#111111", linewidth=2.2, label="actual future")
        condition_values = []
        for method in METHODS:
            item = archive_by_method[method]
            if int(item["origins"][row_index]) != origin:
                raise AssertionError("model origin ordering differs")
            pred = np.asarray(item["predictions"][row_index], dtype=np.float64)
            ax.plot(future_x, pred, linewidth=1.15, alpha=0.9, label=METHOD_LABELS[method])
            mse = float(np.mean((pred - actual) ** 2))
            condition_values.append({"method": method, "seed": item["seed"], "mse_raw_squared_units": mse})
        ax.set_xlim(-336, 95)
        ax.set_xlabel("Hours relative to forecast origin")
        ax.set_ylabel("OT (raw scale)")
        ax.grid(alpha=0.2)
        ax.set_title(f"Origin {origin} · tail96 input · nominal horizon 96 h", fontsize=12)
        y_low, y_high = ax.get_ylim()
        arrow_y = y_high - 0.075 * (y_high - y_low)
        ax.annotate("", xy=(0, arrow_y), xytext=(-97, arrow_y), arrowprops={"arrowstyle": "<->", "color": "#555555", "linewidth": 1.2})
        ax.text(-48.5, arrow_y + 0.015 * (y_high - y_low), "last observation → first target: 97 h", ha="center", va="bottom", fontsize=10, color="#444444")
        ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        short_label = "Worst case" if selection_label.startswith("worst case") else "Pre-registered origin"
        fig.suptitle(f"ETTh1 · {short_label}", fontsize=13)
        if selection_label.startswith("worst case"):
            fig.text(0.5, 0.065, "Selected by the highest seed-mean clean-DLinear tail96 MSE.", ha="center", fontsize=9)
        fig.text(0.5, 0.025, "Learned curves are seed 11 predictions (single runs, not an ensemble).", ha="center", fontsize=9)
        selections.append({
            "station": station,
            "origin": origin,
            "selection_rule": selection_label,
            "tail_gap_hours": 96,
            "last_observed_origin_offset_hours": -97,
            "forecast_horizon_hours": 96,
            "learned_curve_seed": 11,
            "metrics_are_seed_averaged": False,
            "per_method_raw_mse": condition_values,
        })
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.34)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return selections


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--evaluation-root", type=Path, default=DEFAULT_EVALUATIONS)
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_DIR / "runs" / "formal")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ANALYSIS)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if int(plan["conditional_bootstrap"]["primary_block_days"]) != 7:
        raise ValueError("analysis plan primary block length changed from the frozen 7-day specification")
    records, source_hashes = discover_evaluations(args.evaluation_root, args.runs_dir)
    for station in STATIONS:
        data_path = args.data_dir / f"{station}.csv"
        source_hashes[str(data_path.resolve())] = sha256_file(data_path)
    main_rows, raw_per_seed = aggregate_main_metrics(records)
    nonoverlap = aggregate_nonoverlap(records)
    bootstrap_rows, raw_bootstrap = paired_augmentation_analysis(records, plan)
    training_rows = collect_training_cost(records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "main_metrics.csv", main_rows)
    write_csv(args.output_dir / "nonoverlap_metrics.csv", nonoverlap)
    write_csv(args.output_dir / "tailaug_clean_paired_bootstrap.csv", bootstrap_rows)
    write_csv(args.output_dir / "training_cost.csv", training_rows)
    make_main_plot(main_rows, args.output_dir / "main_metrics.png")
    make_bootstrap_plot(bootstrap_rows, args.output_dir / "tailaug_clean_paired_differences.png")
    make_training_cost_plot(training_rows, args.output_dir / "training_cost.png")

    worst_origin_by_station = {}
    for station in STATIONS:
        dlinear_clean = [r for r in records if r["station"] == station and r["method"] == "dlinear_clean"]
        seed_mean = np.mean(np.asarray([
            [r["per_origin"]["tail_k96"][int(origin)]["mse_standardized"] for origin in expected_origins()]
            for r in dlinear_clean
        ], dtype=np.float64), axis=0)
        worst_origin_by_station[station] = int(expected_origins()[int(np.argmax(seed_mean))])
    forecast_selections = []
    forecast_selections.extend(make_forecast_plot(
        records,
        args.data_dir,
        "ETTh1",
        [(11520, "pre-registered primary origin")],
        args.output_dir / "forecast_fixed_etth1.png",
    ))
    forecast_selections.extend(make_forecast_plot(
        records,
        args.data_dir,
        "ETTh1",
        [(worst_origin_by_station["ETTh1"], "worst case: highest seed-mean clean-DLinear tail96 MSE")],
        args.output_dir / "forecast_worst_etth1.png",
    ))

    training_summary = {
        "run_count": len(training_rows),
        "grouped": [],
    }
    for station in STATIONS:
        for method in METHODS[2:]:
            selected = [r for r in training_rows if r["station"] == station and r["method"] == method]
            training_summary["grouped"].append({
                "station": station,
                "method": method,
                "mean_epochs": float(np.mean([r["epochs_completed"] for r in selected])),
                "sd_epochs": float(np.std([r["epochs_completed"] for r in selected], ddof=1)),
                "mean_epoch_seconds_total": float(np.mean([r["epoch_seconds_total"] for r in selected])),
                "sd_epoch_seconds_total": float(np.std([r["epoch_seconds_total"] for r in selected], ddof=1)),
                "mean_run_wall_seconds": float(np.nanmean([r["run_wall_seconds"] for r in selected])),
            })

    main_json = {
        "stage": "post-test frozen analysis",
        "analysis_plan": str(args.plan.resolve()),
        "analysis_plan_sha256": sha256_file(args.plan),
        "evaluation_root": str(args.evaluation_root.resolve()),
        "training_runs_root": str(args.runs_dir.resolve()),
        "stations": list(STATIONS),
        "methods": list(METHODS),
        "conditions": list(CONDITIONS),
        "aggregation": plan["aggregation"],
        "metrics": main_rows,
        "nonoverlap_origin_count": 30,
        "nonoverlap_origins": expected_origins()[::4].tolist(),
        "conditional_bootstrap": {
            **plan["conditional_bootstrap"],
            "contrast": "DLinear tail48-trained minus clean-trained",
            "condition_metrics": bootstrap_rows,
            "method": "circular moving-block; uniformly sampled start, wrap, concatenate, truncate to 117 origins; percentile interval",
        },
        "training_cost": training_summary,
    }
    (args.output_dir / "main_metrics.json").write_text(
        json.dumps(json_safe(main_json), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    pdf_bundle = {
        "analysis_version": 1,
        "stage": "post-test frozen analysis",
        "test_results_accessed": True,
        "analysis_script_sha256": sha256_file(Path(__file__).resolve()),
        "evaluation_root": str(args.evaluation_root.resolve()),
        "training_runs_root": str(args.runs_dir.resolve()),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "analysis_plan": plan,
        "analysis_plan_sha256": sha256_file(args.plan),
        "input_sha256": source_hashes,
        "main_metrics": main_rows,
        "raw_per_seed_origin_metrics": raw_per_seed,
        "nonoverlap_metrics": nonoverlap,
        "augmentation_paired_bootstrap": {
            "summary_rows": bootstrap_rows,
            "raw_origin_differences_and_resampled_means": raw_bootstrap,
        },
        "training_cost_per_seed": training_rows,
        "forecast_example_selection": forecast_selections,
        "secondary_worst_origin_by_station": worst_origin_by_station,
        "figures": {
            "main_metrics": "main_metrics.png",
            "tailaug_clean_paired_differences": "tailaug_clean_paired_differences.png",
            "training_cost": "training_cost.png",
            "forecast_fixed_ETTh1": "forecast_fixed_etth1.png",
            "forecast_worst_ETTh1": "forecast_worst_etth1.png",
        },
        "interpretation_limits": plan["conditional_bootstrap"]["interpretation"],
    }
    (args.output_dir / "results_for_pdf.json").write_text(
        json.dumps(json_safe(pdf_bundle), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({
        "evaluation_count": len(records),
        "learned_training_run_count": len(training_rows),
        "output_dir": str(args.output_dir.resolve()),
        "files": sorted(path.name for path in args.output_dir.iterdir() if path.is_file()),
        "forecast_examples": forecast_selections,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
