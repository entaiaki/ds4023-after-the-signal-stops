"""Train one run using clean validation loss for checkpoint selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiment.data import fit_train_scaler, json_safe, load_station_csv
from experiment.protocol import make_origins
from models import make_model, model_config, parameter_count
from training import augment_batch, fit_with_early_stopping, prepare_training_arrays


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_torch_atomic(path: Path, payload: dict[str, object]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def verify_frozen_config(path: Path, args, data_audit: dict[str, object]) -> dict[str, object]:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    selected_lr = frozen["selected_lrs"][args.station][args.model]
    if not math.isclose(float(selected_lr), float(args.lr), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"CLI learning rate {args.lr} differs from frozen {selected_lr}")
    formal = frozen["formal"]
    expected = {
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "input_length": 336,
        "horizon": 96,
    }
    if args.seed not in formal["seeds"]:
        raise ValueError(f"seed {args.seed} is not in frozen formal seeds")
    for key, actual in expected.items():
        if int(formal[key]) != int(actual):
            raise ValueError(f"CLI {key}={actual} differs from frozen {formal[key]}")
    if args.recipe not in formal["recipes"][args.model]:
        raise ValueError(f"recipe {args.recipe} is not frozen for {args.model}")
    if frozen["data_sha256"][args.station] != data_audit["sha256"]:
        raise ValueError("data file SHA256 differs from frozen config")
    frozen_model = frozen["model_configs"][args.model]
    actual_model = model_config(args.model)
    if frozen_model != actual_model:
        raise ValueError(f"model config differs from frozen config: {frozen_model!r} != {actual_model!r}")
    for relative, expected_sha in frozen["code_sha256"].items():
        source = Path(__file__).resolve().parent / Path(relative)
        if not source.is_file():
            raise ValueError(f"frozen code file is missing: {relative}")
        actual_sha = sha256_file(source)
        if actual_sha != expected_sha:
            raise ValueError(f"code SHA256 mismatch for {relative}: {actual_sha} != {expected_sha}")
    return frozen


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", choices=("ETTh1", "ETTh2"), required=True)
    parser.add_argument("--model", choices=("dlinear", "patchtst"), required=True)
    parser.add_argument("--recipe", choices=("clean", "random48", "tail48"), default="clean")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--run-kind", choices=("pilot", "formal"), required=True)
    parser.add_argument("--frozen-config", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    run_wall_start = time.perf_counter()
    if args.threads < 1 or args.num_workers != 0:
        raise SystemExit("threads must be positive and num-workers must remain 0")
    if args.run_kind == "formal" and args.seed not in (11, 22, 33):
        raise SystemExit("formal seed must be one of 11, 22, 33")
    if args.recipe != "clean" and args.model != "dlinear":
        raise SystemExit("training augmentation is only defined for DLinear")
    if args.run_kind == "formal" and args.frozen_config is None:
        raise SystemExit("formal runs require --frozen-config")
    if args.run_kind == "formal" and not args.frozen_config.is_file():
        raise SystemExit(f"frozen config does not exist: {args.frozen_config}")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if args.output_dir.exists():
        existing_run = [
            args.output_dir / name
            for name in ("run_config.json", "epoch_metrics.jsonl", "checkpoint_best.pt", "checkpoint_latest.pt", "summary.json")
            if (args.output_dir / name).exists()
        ]
        if existing_run and not args.resume:
            raise SystemExit("output directory already contains a run; choose a new directory or use --resume")
        if args.resume and not (args.output_dir / "run_config.json").is_file():
            raise SystemExit("--resume requires the original run_config.json")
    if args.resume and not (args.output_dir / "checkpoint_latest.pt").is_file():
        raise SystemExit("--resume requires checkpoint_latest.pt")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw, data_audit = load_station_csv(args.data_dir / f"{args.station}.csv")
    scaler = fit_train_scaler(raw)
    frozen_path = args.frozen_config.resolve() if args.frozen_config else None
    frozen_sha = None
    if args.run_kind == "formal":
        verify_frozen_config(frozen_path, args, data_audit)
        frozen_sha = sha256_file(frozen_path)
    identity = {
        "station": args.station,
        "model": args.model,
        "recipe": args.recipe,
        "seed": args.seed,
        "learning_rate": args.lr,
        "run_kind": args.run_kind,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "threads": args.threads,
        "device": str(args.device),
        "frozen_config_sha256": frozen_sha,
        "data_sha256": data_audit["sha256"],
    }
    run_config_path = args.output_dir / "run_config.json"
    if args.resume:
        old_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        for key, expected_value in identity.items():
            if old_config.get(key) != expected_value:
                raise SystemExit(f"--resume identity mismatch for {key}: {old_config.get(key)!r} != {expected_value!r}")
    x_np, y_np = prepare_training_arrays(raw, scaler)
    val_origins = make_origins("val")
    x_val_np = np.stack([raw[t - 336 : t] for t in val_origins])
    y_val_np = np.stack([raw[t : t + 96] for t in val_origins])
    x_val_np = scaler.transform(x_val_np).astype(np.float32)[..., None]
    y_val_np = scaler.transform(y_val_np).astype(np.float32)[..., None]
    x_train = torch.from_numpy(x_np)
    y_train = torch.from_numpy(y_np)
    x_val = torch.from_numpy(x_val_np)
    y_val = torch.from_numpy(y_val_np)

    model = make_model(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    augment_rng = np.random.default_rng(args.seed ^ 0xA09E31)
    shuffle_rng = np.random.default_rng(args.seed ^ 0x74D12B)
    batch = args.batch_size
    history: list[dict[str, object]] = []
    start_epoch = 0
    best_state = None
    best_epoch = 0
    best_val_loss = float("inf")
    epochs_since = 0
    best_path = args.output_dir / "checkpoint_best.pt"
    latest_path = args.output_dir / "checkpoint_latest.pt"

    if args.resume:
        if not latest_path.is_file():
            raise SystemExit("--resume requested but checkpoint_latest.pt is absent")
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        saved_config = saved.get("config", {})
        for key, expected_value in identity.items():
            if saved_config.get(key) != expected_value:
                raise SystemExit(f"--resume checkpoint identity mismatch for {key}")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start_epoch = int(saved["epoch"])
        best_state = saved["best_model_state"]
        best_epoch = int(saved["best_epoch"])
        best_val_loss = float(saved["best_val_loss"])
        epochs_since = int(saved["epochs_since_improvement"])
        history = list(saved["history"])
        augment_rng.bit_generator.state = saved["augment_rng_state"]
        shuffle_rng.bit_generator.state = saved["shuffle_rng_state"]
        torch.set_rng_state(saved["torch_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])

    model.eval()
    # Device-specific forward warmup is outside epoch timing and recorded.
    sync_device(device)
    warmup_start = time.perf_counter()
    with torch.no_grad():
        model(torch.zeros((min(batch, 4), 336, 1), dtype=torch.float32, device=device))
    sync_device(device)
    warmup_seconds = time.perf_counter() - warmup_start
    model.train()
    epoch_timing: dict[int, dict[str, float]] = {}
    samples_per_epoch: dict[int, int] = {}

    def train_epoch(epoch: int) -> float:
        model.train()
        sync_device(device)
        start = time.perf_counter()
        order = shuffle_rng.permutation(len(x_train))
        total_squared = 0.0
        total_count = 0
        for offset in range(0, len(order), batch):
            ids = order[offset : offset + batch]
            xb_np = x_train[ids].numpy()
            if args.recipe == "clean":
                xb_aug = xb_np
            else:
                recipe = "random48" if args.recipe == "random48" else "tail48"
                xb_aug, _ = augment_batch(xb_np, recipe, augment_rng)
            xb = torch.from_numpy(np.ascontiguousarray(xb_aug)).to(device)
            yb = y_train[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = F.mse_loss(prediction, yb)
            loss.backward()
            optimizer.step()
            total_squared += float(((prediction.detach() - yb) ** 2).sum().item())
            total_count += yb.numel()
        sync_device(device)
        epoch_timing.setdefault(epoch, {})["train_seconds"] = time.perf_counter() - start
        samples_per_epoch[epoch] = len(x_train)
        return total_squared / total_count

    def validate_epoch(epoch: int) -> float:
        model.eval()
        sync_device(device)
        start = time.perf_counter()
        total_squared = 0.0
        total_count = 0
        with torch.inference_mode():
            for offset in range(0, len(x_val), batch):
                xb = x_val[offset : offset + batch].to(device)
                yb = y_val[offset : offset + batch].to(device)
                prediction = model(xb)
                total_squared += float(((prediction - yb) ** 2).sum().item())
                total_count += yb.numel()
        sync_device(device)
        epoch_timing.setdefault(epoch, {})["val_seconds"] = time.perf_counter() - start
        return total_squared / total_count

    config = {
        **identity,
        "station": args.station,
        "model": args.model,
        "recipe": args.recipe,
        "seed": args.seed,
        "selection_split": "val",
        "selection_metric": "clean_standardized_mse",
        "test_access": False,
        "input_length": 336,
        "horizon": 96,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "threads": args.threads,
        "num_workers": args.num_workers,
        "device": str(device),
        "scaler": scaler.as_dict(),
        "data_audit": data_audit,
        "frozen_config_path": str(frozen_path) if frozen_path else None,
        "frozen_config_sha256": frozen_sha,
        "model_config": model_config(args.model),
        "parameter_count": parameter_count(model),
    }
    write_json(run_config_path, config)

    def on_epoch(row: dict[str, float | int], improved_state: dict[str, torch.Tensor] | None) -> None:
        epoch = int(row["epoch"])
        row["train_seconds"] = float(epoch_timing[epoch]["train_seconds"])
        row["val_seconds"] = float(epoch_timing[epoch]["val_seconds"])
        row["epoch_seconds"] = float(row["train_seconds"] + row["val_seconds"])
        row["samples"] = int(samples_per_epoch[epoch])
        with (args.output_dir / "epoch_metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if improved_state is not None:
            save_torch_atomic(best_path, {
                "format_version": 1,
                "model_state": improved_state,
                "best_epoch": epoch,
                "best_val_loss": float(row["val_loss"]),
                "config": config,
            })
        latest_payload = {
            "format_version": 1,
            "config": config,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "best_model_state": improved_state if improved_state is not None else outcome_state["best_model_state"],
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_epoch": outcome_state["best_epoch"],
            "best_val_loss": outcome_state["best_val_loss"],
            "epochs_since_improvement": outcome_state["epochs_since_improvement"],
            "history": outcome_state["history"],
            "augment_rng_state": augment_rng.bit_generator.state,
            "shuffle_rng_state": shuffle_rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
        }
        if device.type == "cuda":
            latest_payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        save_torch_atomic(latest_path, latest_payload)

    # The callback needs the evolving best metadata; this mutable view is
    # updated by a thin wrapper around the fit callback below.
    outcome_state: dict[str, object] = {
        "best_model_state": best_state,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_since_improvement": epochs_since,
        "history": history,
    }
    original_on_epoch = on_epoch

    def checkpoint_callback(row, improved_state):
        if improved_state is not None:
            outcome_state["best_model_state"] = improved_state
            outcome_state["best_epoch"] = int(row["epoch"])
            outcome_state["best_val_loss"] = float(row["val_loss"])
            outcome_state["epochs_since_improvement"] = 0
        else:
            outcome_state["epochs_since_improvement"] = int(outcome_state["epochs_since_improvement"]) + 1
        outcome_state["history"] = [*history, *run_history]
        original_on_epoch(row, improved_state)

    run_history: list[dict[str, float | int]] = []
    # Keep the callback history pointer synchronized with the helper's rows.
    def on_epoch_wrapped(row, improved_state):
        timing = epoch_timing[int(row["epoch"])]
        row["train_seconds"] = float(timing["train_seconds"])
        row["val_seconds"] = float(timing["val_seconds"])
        row["epoch_seconds"] = float(row["train_seconds"] + row["val_seconds"])
        row["samples"] = int(samples_per_epoch[int(row["epoch"])])
        run_history.append(dict(row))
        checkpoint_callback(row, improved_state)
        print(
            f"epoch={row['epoch']} train_loss={row['train_loss']:.8f} "
            f"clean_val_mse={row['val_loss']:.8f} epoch_seconds={row['epoch_seconds']:.3f}",
            flush=True,
        )

    outcome = fit_with_early_stopping(
        model,
        train_epoch,
        validate_epoch,
        max_epochs=args.max_epochs,
        patience=args.patience,
        start_epoch=start_epoch,
        best_state=best_state,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        epochs_since_improvement=epochs_since,
        history=history,
        on_epoch=on_epoch_wrapped,
    )
    # Always reload the persisted best snapshot so returned artifacts match
    # the model state selected by clean validation loss.
    best_saved = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_saved["model_state"])
    summary = {
        **config,
        "warmup_seconds": warmup_seconds,
        "epochs_completed": outcome["epochs_completed"],
        "best_epoch": outcome["best_epoch"],
        "best_val_loss": outcome["best_val_loss"],
        "epoch_seconds_total": float(sum(float(item.get("epoch_seconds", 0)) for item in history + run_history)),
        "run_wall_seconds": float(time.perf_counter() - run_wall_start),
        "best_checkpoint": str(best_path.resolve()),
        "latest_checkpoint": str(latest_path.resolve()),
        "test_access": False,
    }
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
