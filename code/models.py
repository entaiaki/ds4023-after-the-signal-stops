"""Thin, explicit wrappers around the pinned official model implementations."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

CODE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = CODE_DIR / "vendor"


def model_config(model_name: str) -> dict[str, object]:
    if model_name == "dlinear":
        return {
            "input_length": 336,
            "horizon": 96,
            "channels": 1,
            "moving_average_kernel": 25,
            "individual": False,
            "implementation": "official LTSF-Linear DLinear",
        }
    if model_name == "patchtst":
        return {
            "input_length": 336,
            "horizon": 96,
            "channels": 1,
            "layers": 2,
            "d_model": 64,
            "heads": 4,
            "feedforward": 128,
            "patch_length": 16,
            "stride": 8,
            "padding_patch": "end",
            "dropout": 0.2,
            "fc_dropout": 0.0,
            "head_dropout": 0.0,
            "revin": True,
            "affine": False,
            "subtract_last": False,
            "decomposition": False,
            "individual": False,
            "implementation": "official PatchTST supervised",
        }
    raise ValueError("model_name must be 'dlinear' or 'patchtst'")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import pinned source {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_model(model_name: str) -> nn.Module:
    """Build official DLinear or PatchTST with the frozen candidate settings."""
    if model_name == "dlinear":
        module = _load_module("vendored_dlinear", VENDOR_DIR / "LTSF-Linear" / "models" / "DLinear.py")
        config = SimpleNamespace(
            seq_len=336,
            pred_len=96,
            enc_in=1,
            individual=False,
        )
        return module.Model(config)

    if model_name == "patchtst":
        source_root = VENDOR_DIR / "PatchTST" / "PatchTST_supervised"
        source_root_text = str(source_root)
        if source_root_text not in sys.path:
            sys.path.insert(0, source_root_text)
        module = _load_module("vendored_patchtst_model", source_root / "models" / "PatchTST.py")
        config = SimpleNamespace(
            seq_len=336,
            pred_len=96,
            enc_in=1,
            e_layers=2,
            n_heads=4,
            d_model=64,
            d_ff=128,
            dropout=0.2,
            fc_dropout=0.0,
            head_dropout=0.0,
            individual=False,
            patch_len=16,
            stride=8,
            padding_patch="end",
            revin=True,
            affine=False,
            subtract_last=False,
            decomposition=False,
            kernel_size=25,
        )
        return module.Model(config)

    raise ValueError("model_name must be 'dlinear' or 'patchtst'")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
