#!/usr/bin/env python3
"""Exp3: peak memory of the MetaSchedule search (contention/tvm_tune.py).

Runs the real 'fast' recipe (evolutionary, LocalBuilder/LocalRunner) with a
reduced budget (default 50 trials/task) into a fresh memtest work_dir, so the
formal databases are never touched.

Usage:
    conda run -n dnnmc3 python mem_overhead/run_exp3_tune.py
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "contention"))

from tvm_recipes import MODEL_BATCHES  # noqa: E402

MODELS = ["vgg11", "vgg16", "vgg19", "resnet18", "resnet34", "resnet50",
          "alexnet", "googlenet", "mobilenet_v2", "shufflenet_v2_x1_0",
          "squeezenet1_0"]
TRIALS_PER_TASK = 50
RECIPE = "fast"
TUNE_MEMTEST = REPO / "contention" / "output" / "tvm_tune_memtest"
RESULTS = REPO / "mem_overhead" / "results" / "exp3"
MONITOR = REPO / "mem_overhead" / "mem_monitor.py"
TVM_TUNE = REPO / "contention" / "tvm_tune.py"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--trials-per-task", type=int, default=TRIALS_PER_TASK)
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]

    for model in models:
        batch = MODEL_BATCHES.get(model, 1)
        work_dir = TUNE_MEMTEST / f"{model}_b{batch}_fast{args.trials_per_task}"
        if work_dir.exists():
            shutil.rmtree(work_dir)  # fresh DB only: never resume into a memtest dir
        run_dir = RESULTS / model
        cmd = [sys.executable, str(MONITOR),
               "--interval-ms", "1000",
               "--tag", r"tuner=tvm_tune\.py",
               "--out", str(run_dir),
               "--",
               sys.executable, str(TVM_TUNE),
               "--model", model, "--recipe", RECIPE,
               "--trials-per-task", str(args.trials_per_task),
               "--work-dir", str(work_dir)]
        print(f"[exp3] {model} b{batch}: {args.trials_per_task} trials/task -> {work_dir}")
        rc = subprocess.run(cmd).returncode
        n_records = None
        records_file = work_dir / "database_tuning_record.json"
        if records_file.exists():
            with open(records_file) as f:
                n_records = sum(1 for line in f if line.strip())
        with open(run_dir / "meta.json", "w") as f:
            json.dump({"exp": "exp3", "model": model, "batch": batch,
                       "recipe": RECIPE, "trials_per_task": args.trials_per_task,
                       "work_dir": str(work_dir), "n_records": n_records,
                       "rc": rc}, f, indent=2)
        if rc != 0:
            print(f"[exp3] WARNING rc={rc} for {model}", file=sys.stderr)
    print("\n[exp3] done")


if __name__ == "__main__":
    main()
