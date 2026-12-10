#!/usr/bin/env python3
"""Exp4: peak memory of compiling the victim .so (CPU / MetaSchedule path).

For every model with a fast tuning database (all 11), runs tvm_victim.py in
compile-only mode (--no-cache --runs 0 --warmup 0) into a dedicated memtest
cache dir, so the formal tvm_cache/ is never touched. The measured process
covers torch.export -> compile_relax(database) -> export_library plus the
one-shot numerical verification that is part of the build path.

Usage:
    conda run -n dnnmc3 python mem_overhead/run_exp4_compile.py
"""

import argparse
import glob
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "contention"))

from tvm_recipes import MODEL_BATCHES, tune_work_dir  # noqa: E402

MODELS = ["vgg11", "vgg16", "vgg19", "resnet18", "resnet34", "resnet50",
          "alexnet", "googlenet", "mobilenet_v2", "shufflenet_v2_x1_0",
          "squeezenet1_0"]
RECIPE = "fast"
CACHE_MEMTEST = REPO / "contention" / "output" / "tvm_cache_memtest"
RESULTS = REPO / "mem_overhead" / "results" / "exp4"
MONITOR = REPO / "mem_overhead" / "mem_monitor.py"
TVM_VICTIM = REPO / "contention" / "tvm_victim.py"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]

    for model in models:
        batch = MODEL_BATCHES.get(model, 1)
        db = tune_work_dir(model, batch, "fast")
        if not (db / "database_tuning_record.json").exists():
            print(f"[exp4] {model}: fast DB missing ({db}), skipping")
            continue
        run_dir = RESULTS / model
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(MONITOR),
               "--interval-ms", "200",
               "--tag", r"compiler=tvm_victim\.py",
               "--out", str(run_dir),
               "--",
               sys.executable, str(TVM_VICTIM),
               "--model", model, "--batch-size", str(batch),
               "--input-size", "224",
               "--warmup", "0", "--runs", "0",
               "--torch-threads", "3", "--recipe", RECIPE,
               "--tvm-db", str(db),
               "--no-cache", "--tvm-cache-dir", str(CACHE_MEMTEST),
               "--layers-csv", str(run_dir / f"{model}_layers.csv")]
        print(f"[exp4] {model} b{batch}: compile-only ...")
        rc = subprocess.run(cmd).returncode
        so_hits = sorted(glob.glob(str(CACHE_MEMTEST / f"{model}_b{batch}_*.so")))
        so_bytes = pathlib.Path(so_hits[-1]).stat().st_size if so_hits else None
        with open(run_dir / "meta.json", "w") as f:
            json.dump({"exp": "exp4", "model": model, "batch": batch,
                       "recipe": RECIPE, "db": str(db),
                       "so_bytes": so_bytes, "rc": rc}, f, indent=2)
        if rc != 0:
            print(f"[exp4] WARNING rc={rc} for {model}", file=sys.stderr)
    print("\n[exp4] done")


if __name__ == "__main__":
    main()
