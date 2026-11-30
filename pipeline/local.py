"""Run a stage file on this machine (no server): stage it under a local root and start the step runner.

The run folder gets run.json (the stage minus its uploads), code -> this repository (a symlink, so steps see
src/, configs/ and data/ exactly as on a server), and the stage's "inputs" copied into place. Inputs that name
another run's files (runs/<server>/<run>/...) must exist locally; use --input TARGET=PATH to point one elsewhere.
Steps then run as on a server: one GPU per running step (list them with --gpus), finished steps are skipped on
restart, "{runs}" is --root, so a scoring stage can read the outputs of a generation stage run under the same root.

    python pipeline/local.py experiments/3-translation/specs/p1-translate.json --gpus 0,1
    python pipeline/local.py experiments/3-translation/specs/p1-score.json --gpus 0,1      # reads {runs}/p1-translate-1
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--root", type=Path, default=REPO / "runs" / "local")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"), help="comma-separated GPU indices")
    parser.add_argument("--input", action="append", default=[], help="TARGET=PATH: take this input from PATH instead")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    run = args.root.resolve() / spec["run_id"]
    (run / "out").mkdir(parents=True, exist_ok=True)
    code = run / "code"
    if not code.exists():
        code.symlink_to(REPO, target_is_directory=True)
    override = dict(x.split("=", 1) for x in args.input)
    missing = []
    for target, source in spec.get("inputs", {}).items():
        source = Path(override.get(target, source)).expanduser()
        source = source if source.is_absolute() else REPO / source
        destination = run / target
        if destination.exists():
            continue
        if not source.exists():
            missing.append(f"{target} <- {source}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, destination)
    if missing:
        sys.exit("Missing inputs (pass --input TARGET=PATH for each):\n  " + "\n  ".join(missing))
    (run / "run.json").write_text(json.dumps({k: v for k, v in spec.items() if k != "inputs"}, indent=1))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, PYTHONPATH=str(REPO / "src"))
    print(f"running {spec['run_id']} in {run} on GPU(s) {args.gpus}", flush=True)
    sys.exit(subprocess.call([sys.executable, str(REPO / "pipeline/run.py"), "--run-dir", str(run)], env=env))


if __name__ == "__main__":
    main()
