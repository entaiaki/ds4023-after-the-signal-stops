"""Evaluate one checkpoint or baseline; test evaluation is separately gated."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment.data import (
    fit_train_scaler,
    json_safe,
    last_observed_baseline,
    load_station_csv,
    prepare_window,
    seasonal_naive_baseline,
)
from experiment.protocol import MASK_SEEDS, MISSING_COUNTS, make_origins
from models import make_model, model_config, parameter_count


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_config(path: Path, station: str, data_audit: dict[str, object], model_name: str | None = None) -> dict[str, object]:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["data_sha256"][station] != data_audit["sha256"]:
        raise ValueError("current data SHA256 differs from frozen config")
    if model_name in {"dlinear", "patchtst"}:
        if frozen["model_configs"][model_name] != model_config(model_name):
            raise ValueError("current model config differs from frozen config")
    for relative, expected_sha in frozen["code_sha256"].items():
        source = Path(__file__).resolve().parent / Path(relative)
        if not source.is_file():
            raise ValueError(f"frozen code file is missing: {relative}")
        actual_sha = sha256_file(source)
        if actual_sha != expected_sha:
            raise ValueError(f"code SHA256 mismatch for {relative}: {actual_sha} != {expected_sha}")
    return frozen


def conditions() -> list[dict[str, object]]:
    result: list[dict[str, object]] = [{"kind": "clean", "k": 0, "mask_seed": None, "name": "clean"}]
    for k in MISSING_COUNTS:
        for seed in MASK_SEEDS:
            result.append({"kind": "random", "k": k, "mask_seed": seed, "name": f"random_k{k}_seed{seed}"})
    for kind in ("internal", "tail"):
        for k in MISSING_COUNTS:
            result.append({"kind": kind, "k": k, "mask_seed": None, "name": f"{kind}_k{k}"})
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", choices=("ETTh1", "ETTh2"), required=True)
    parser.add_argument("--model", choices=("dlinear", "patchtst", "last", "seasonal"), required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--frozen-config", type=Path)
    parser.add_argument("--confirm-test-frozen", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def build_condition_arrays(raw, scaler, station, split, origin_values, condition):
    xs, masks, ys = [], [], []
    for origin in origin_values:
        sample = prepare_window(
            raw=raw,
            origin=int(origin),
            split=split,
            station=station,
            mask_kind=str(condition["kind"]),
            k=int(condition["k"]),
            scaler=scaler,
            mask_seed=condition["mask_seed"],
        )
        xs.append(sample["x"][:, 0])
        masks.append(sample["mask"])
        ys.append(sample["target_raw"][:, 0])
    return np.stack(xs).astype(np.float32), np.stack(masks).astype(bool), np.stack(ys).astype(np.float32)


def main() -> None:
    args = make_parser().parse_args()
    if args.threads < 1 or args.num_workers != 0:
        raise SystemExit("threads must be positive and num-workers must remain 0")
    if args.model in {"last", "seasonal"} and args.checkpoint:
        raise SystemExit("baseline evaluation does not accept a checkpoint")
    if args.model in {"dlinear", "patchtst"} and args.checkpoint is None:
        raise SystemExit("learned model evaluation requires --checkpoint")
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    raw, data_audit = load_station_csv(args.data_dir / f"{args.station}.csv")
    scaler = fit_train_scaler(raw)
    if checkpoint is not None:
        run_config = checkpoint.get("config", {})
        if run_config.get("station") != args.station or run_config.get("model") != args.model:
            raise SystemExit("checkpoint station/model does not match evaluation request")
        if run_config.get("data_sha256") != data_audit["sha256"]:
            raise SystemExit("checkpoint data SHA256 does not match current data")
        if run_config.get("scaler") != scaler.as_dict():
            raise SystemExit("checkpoint training scaler differs from current training rows")
        if run_config.get("model_config") != model_config(args.model):
            raise SystemExit("checkpoint model config differs from current wrapper config")
    frozen_path = args.frozen_config.resolve() if args.frozen_config else None
    frozen_sha = sha256_file(frozen_path) if frozen_path and frozen_path.is_file() else None
    if args.split == "test":
        if not args.confirm_test_frozen or frozen_path is None or frozen_sha is None:
            raise SystemExit("test evaluation requires --frozen-config and --confirm-test-frozen")
        frozen = verify_frozen_config(frozen_path, args.station, data_audit, args.model)
        if args.model in {"dlinear", "patchtst"}:
            selected_lr = frozen["selected_lrs"][args.station][args.model]
            if float(run_config.get("learning_rate")) != float(selected_lr):
                raise SystemExit("checkpoint learning rate does not match frozen selection")
            if run_config.get("run_kind") != "formal":
                raise SystemExit("test evaluation is only allowed for formal checkpoints")
            if run_config.get("frozen_config_sha256") != frozen_sha:
                raise SystemExit("checkpoint was trained under a different frozen config hash")
    elif args.confirm_test_frozen:
        raise SystemExit("--confirm-test-frozen only applies to --split test")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.output_dir.exists() and any((args.output_dir / name).exists() for name in ("predictions.npz", "per_origin_metrics.csv", "evaluation_summary.json")):
        raise SystemExit("output directory already contains an evaluation; choose a new directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    origins = np.asarray(list(make_origins(args.split)), dtype=np.int64)
    conditions_list = conditions()

    model = None
    parameter_total = 0
    if args.model in {"dlinear", "patchtst"}:
        model = make_model(args.model).to(device)
        state = checkpoint["model_state"]
        model.load_state_dict(state, strict=True)
        model.eval()
        parameter_total = parameter_count(model)

    warmup_seconds = 0.0
    if model is not None:
        sync_device(device)
        warmup_start = time.perf_counter()
        with torch.inference_mode():
            sample = torch.zeros((min(args.batch_size, 4), 336, 1), dtype=torch.float32, device=device)
            model(sample)
            model(sample)
        sync_device(device)
        warmup_seconds = time.perf_counter() - warmup_start

    predictions_std = np.empty((len(origins), len(conditions_list), 96), dtype=np.float32)
    predictions_raw = np.empty_like(predictions_std)
    target_raw = None
    mask_matrix = np.empty((len(origins), len(conditions_list), 336), dtype=bool)
    timing_rows: list[dict[str, object]] = []
    metrics_rows: list[dict[str, object]] = []
    batch_size = args.batch_size

    for condition_index, condition in enumerate(conditions_list):
        data_start = time.perf_counter()
        x_values, masks, y_values = build_condition_arrays(
            raw, scaler, args.station, args.split, origins, condition
        )
        data_prepare_seconds = time.perf_counter() - data_start
        if target_raw is None:
            target_raw = y_values
        elif not np.array_equal(target_raw, y_values):
            raise AssertionError("targets changed across input masks")
        mask_matrix[:, condition_index, :] = masks
        standardized_prediction = np.empty((len(origins), 96), dtype=np.float32)

        if model is None:
            condition_start = time.perf_counter()
            for i, origin in enumerate(origins):
                window = raw[int(origin) - 336 : int(origin)]
                if args.model == "last":
                    values = last_observed_baseline(window, masks[i])
                else:
                    values = seasonal_naive_baseline(window, masks[i], int(origin))
                standardized_prediction[i] = scaler.transform(values).astype(np.float32)
            inference_seconds = time.perf_counter() - condition_start
        else:
            sync_device(device)
            condition_start = time.perf_counter()
            with torch.inference_mode():
                for offset in range(0, len(origins), batch_size):
                    xb = torch.from_numpy(x_values[offset : offset + batch_size, :, None]).to(device)
                    yhat = model(xb).squeeze(-1)
                    standardized_prediction[offset : offset + len(yhat)] = yhat.detach().cpu().numpy()
            sync_device(device)
            inference_seconds = time.perf_counter() - condition_start

        raw_prediction = scaler.inverse(standardized_prediction).astype(np.float32)
        predictions_std[:, condition_index, :] = standardized_prediction
        predictions_raw[:, condition_index, :] = raw_prediction
        squared = (standardized_prediction - scaler.transform(y_values)) ** 2
        absolute = np.abs(raw_prediction - y_values)
        for i, origin in enumerate(origins):
            metrics_rows.append({
                "origin": int(origin),
                "condition": str(condition["name"]),
                "kind": str(condition["kind"]),
                "k": int(condition["k"]),
                "mask_seed": "" if condition["mask_seed"] is None else int(condition["mask_seed"]),
                "mse_standardized": float(squared[i].mean()),
                "mae_raw": float(absolute[i].mean()),
            })
        timing_rows.append({
            "condition": str(condition["name"]),
            "origins": int(len(origins)),
            "data_prepare_seconds": float(data_prepare_seconds),
            "inference_seconds": float(inference_seconds),
            "seconds_per_origin": float(inference_seconds / max(1, len(origins))),
        })

    # Random reporting averages precomputed point losses over masks and horizon
    # at each origin; it never computes loss from mask-averaged predictions.
    for k in MISSING_COUNTS:
        idx = [i for i, c in enumerate(conditions_list) if c["kind"] == "random" and c["k"] == k]
        mse_cube = np.mean(
            (predictions_std[:, idx, :] - scaler.transform(target_raw)[:, None, :]) ** 2,
            axis=1,
        )
        mae_cube = np.mean(np.abs(predictions_raw[:, idx, :] - target_raw[:, None, :]), axis=1)
        for i, origin in enumerate(origins):
            metrics_rows.append({
                "origin": int(origin),
                "condition": f"random_k{k}_mean5_loss",
                "kind": "random_mean5_loss",
                "k": int(k),
                "mask_seed": "all",
                "mse_standardized": float(mse_cube[i].mean()),
                "mae_raw": float(mae_cube[i].mean()),
            })

    np.savez_compressed(
        args.output_dir / "predictions.npz",
        origins=origins,
        condition_names=np.asarray([c["name"] for c in conditions_list], dtype="U40"),
        condition_kinds=np.asarray([c["kind"] for c in conditions_list], dtype="U12"),
        condition_ks=np.asarray([c["k"] for c in conditions_list], dtype=np.int16),
        mask_seeds=np.asarray([-1 if c["mask_seed"] is None else c["mask_seed"] for c in conditions_list], dtype=np.int32),
        masks=mask_matrix,
        predictions_standardized=predictions_std,
        predictions_raw=predictions_raw,
        targets_raw=target_raw,
        train_scaler=np.asarray([scaler.mean, scaler.std], dtype=np.float64),
    )
    with (args.output_dir / "per_origin_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics_rows[0]))
        writer.writeheader()
        writer.writerows(metrics_rows)

    logical_names = (
        "clean",
        "random_k24_mean5_loss",
        "random_k96_mean5_loss",
        "internal_k24",
        "internal_k96",
        "tail_k24",
        "tail_k96",
    )
    logical_summary: dict[str, dict[str, float]] = {}
    for name in logical_names:
        selected = [row for row in metrics_rows if row["condition"] == name]
        if len(selected) != len(origins):
            raise AssertionError(f"logical condition {name} did not produce one row per origin")
        logical_summary[name] = {
            "mean_per_origin_mse_standardized": float(np.mean([row["mse_standardized"] for row in selected])),
            "mean_per_origin_mae_raw": float(np.mean([row["mae_raw"] for row in selected])),
            "origin_count": int(len(selected)),
        }

    report = {
        "station": args.station,
        "model": args.model,
        "split": args.split,
        "origin_count": int(len(origins)),
        "conditions": [c["name"] for c in conditions_list],
        "logical_conditions_7": logical_summary,
        "parameter_count": parameter_total,
        "inference_warmup_seconds": float(warmup_seconds),
        "data_audit": data_audit,
        "scaler": scaler.as_dict(),
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "checkpoint_sha256": sha256_file(args.checkpoint) if args.checkpoint else None,
        "checkpoint_best_epoch": checkpoint.get("best_epoch") if checkpoint else None,
        "frozen_config_path": str(frozen_path) if frozen_path else None,
        "frozen_config_sha256": frozen_sha,
        "inference_timing": timing_rows,
        "prediction_file": str((args.output_dir / "predictions.npz").resolve()),
        "metrics_file": str((args.output_dir / "per_origin_metrics.csv").resolve()),
        "test_access": args.split == "test",
    }
    report_path = args.output_dir / "evaluation_summary.json"
    report_path.write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
