"""Run the frozen pipelines from an extracted DS4023 course project archive."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "evidence" / "frozen_config.json"


def run(script, *args):
    subprocess.run(
        [sys.executable, "-B", "-u", str(ROOT / "code" / script), *map(str, args)],
        cwd=ROOT, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--output", type=Path, default=Path("reproduction"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Choose an empty output directory: {output}")

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    form = frozen["formal"]
    run("prepare_data.py")
    train_dir = output / "runs"
    eval_dir = output / "evaluation"
    common = ["--device", args.device, "--frozen-config", FROZEN, "--batch-size", form["batch_size"]]
    learned_runs = []
    for station, rates in frozen["selected_lrs"].items():
        for model, recipes in form["recipes"].items():
            for recipe in recipes:
                for seed in form["seeds"]:
                    name = f"{station}-{model}-{recipe}-s{seed}"
                    run("train.py", "--station", station, "--model", model, "--recipe", recipe,
                        "--seed", seed, "--lr", rates[model], "--run-kind", "formal",
                        "--max-epochs", form["max_epochs"], "--patience", form["patience"],
                        "--output-dir", train_dir / name, *common)
                    learned_runs.append((station, model, name))

    eval_args = [*common, "--split", "test", "--confirm-test-frozen"]
    for station, model, name in learned_runs:
        run("evaluate.py", "--station", station, "--model", model,
            "--checkpoint", train_dir / name / "checkpoint_best.pt",
            "--output-dir", eval_dir / name, *eval_args)
    for station in frozen["selected_lrs"]:
        for model in ("last", "seasonal"):
            run("evaluate.py", "--station", station, "--model", model,
                "--output-dir", eval_dir / f"{station}-{model}", *eval_args)
    run("analyze_results.py", "--evaluation-root", eval_dir, "--runs-dir", train_dir,
        "--output-dir", output / "analysis")


if __name__ == "__main__":
    main()
