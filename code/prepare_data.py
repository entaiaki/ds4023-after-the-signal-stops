"""Fetch the pinned ETTh1/ETTh2 inputs and verify their frozen SHA256."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

PINNED = {
    "ETTh1": {
        "url": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv",
        "sha256": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
        "bytes": 2589657,
    },
    "ETTh2": {
        "url": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh2.csv",
        "sha256": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
        "bytes": 2417960,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_one(name: str, destination: Path, timeout: int = 60) -> dict[str, object]:
    spec = PINNED[name]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        actual = sha256_file(destination)
        if actual == spec["sha256"]:
            return {"name": name, "path": str(destination.resolve()), "sha256": actual, "status": "verified-existing"}
        raise FileExistsError(
            f"{destination} exists but has SHA256 {actual}; preserved it. "
            "Move it aside manually before fetching the pinned source."
        )

    request = urllib.request.Request(spec["url"], headers={"User-Agent": "study-planner-experiment/1.0"})
    fd, temp_name = tempfile.mkstemp(prefix=f".{name}-", suffix=".download", dir=destination.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temp_path.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        size = temp_path.stat().st_size
        actual = sha256_file(temp_path)
        if size != spec["bytes"] or actual != spec["sha256"]:
            raise ValueError(
                f"{name} download mismatch: bytes={size}, sha256={actual}; "
                f"expected bytes={spec['bytes']}, sha256={spec['sha256']}"
            )
        # Destination was checked absent and same-directory replace is atomic.
        os.replace(temp_path, destination)
        return {"name": name, "path": str(destination.resolve()), "sha256": actual, "bytes": size, "status": "downloaded-and-verified"}
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parent.parent / "data"
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    rows = [fetch_one(name, output / f"{name}.csv") for name in PINNED]
    manifest = {
        "dataset_repository": "https://github.com/zhouhaoyi/ETDataset",
        "commit": "1d16c8f4f943005d613b5bc962e9eeb06058cf07",
        "license": "CC BY-ND 4.0",
        "datasets": rows,
        "redistribution": "raw CSV inputs are not bundled by this code package",
    }
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
