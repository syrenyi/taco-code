#!/usr/bin/env python3
"""End-to-end driver for the TVM two-recipe trace collection (11-model interface).

Per model (batches from the manifest in tvm_recipes.py) and per selected
recipe, in order:

  tune     ensure each db_profile's tuning database exists and covers every
           task (resumes accumulate; a covered database is skipped)
  warm     compile + numerically verify the .so OUTSIDE any probe window (a
           first compile inside run_experiment would pollute the probe's idle
           baseline with ~25-40 s of multicore CPU)
  collect  run_experiment --engine tvm --tvm-recipe ... (probe + victim, formal
           protocol: victim cores 1-3 x 3 threads, probe on core 0) followed by
           analyze_trace; an already-analyzed run dir is skipped
  analyze  re-run analyze_trace over existing run dirs (standalone use)
  eval     eval_tvm_transfer over everything collected vs the PyTorch formal set

Examples:
    conda run -n dnnmc3 python contention/tvm_pipeline.py \
        --models vgg16,resnet18,mobilenet_v2 --recipes fast,quiet --stage all
    conda run -n dnnmc3 python contention/tvm_pipeline.py --models all --stage collect
    conda run -n dnnmc3 python contention/tvm_pipeline.py --models vgg16 --stage tune
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tvm_recipes import (DEFAULT_VICTIM_CORES, DEFAULT_VICTIM_THREADS,
                         MODEL_BATCHES, RECIPES, profile_owners,
                         tune_work_dir)

HERE = Path(__file__).resolve().parent


def run(cmd):
    print(f"\n+ {' '.join(str(c) for c in cmd)}", flush=True)
    return subprocess.run([str(c) for c in cmd]).returncode


def run_dirs(recipe, model, batch):
    return sorted((HERE / "output").glob(f"tvm_{recipe}_{model}_b{batch}_*"))


def analyzed_dirs(recipe, model, batch):
    return [d for d in run_dirs(recipe, model, batch)
            if (d / "analysis_summary.json").exists()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="vgg16,resnet18,mobilenet_v2",
                    help=f"comma list or 'all' ({len(MODEL_BATCHES)}-model "
                         f"manifest in tvm_recipes.py)")
    ap.add_argument("--recipes", default="fast,quiet",
                    help=f"comma list from {sorted(RECIPES)}")
    ap.add_argument("--stage", default="all",
                    choices=["tune", "warm", "collect", "analyze", "eval", "all"])
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--trials-per-task", type=int, default=None,
                    help="override the recipe's per-task tuning budget")
    ap.add_argument("--force", action="store_true",
                    help="re-tune covered databases / collect into a fresh "
                         "run dir even if one exists")
    args = ap.parse_args()

    models = (list(MODEL_BATCHES) if args.models == "all"
              else [m.strip() for m in args.models.split(",")])
    unknown = [m for m in models if m not in MODEL_BATCHES]
    if unknown:
        sys.exit(f"unknown models {unknown}; manifest: {sorted(MODEL_BATCHES)}")
    recipes = [r.strip() for r in args.recipes.split(",")]
    unknown = [r for r in recipes if r not in RECIPES]
    if unknown:
        sys.exit(f"unknown recipes {unknown}; registry: {sorted(RECIPES)}")

    stages = (["tune", "warm", "collect", "eval"] if args.stage == "all"
              else [args.stage])
    owners = profile_owners(recipes)

    print(f"plan: models={[(m, MODEL_BATCHES[m]) for m in models]} "
          f"recipes={recipes} stages={stages}", flush=True)

    for model in models:
        batch = MODEL_BATCHES[model]

        if "tune" in stages:
            for profile, owner in owners.items():
                wd = tune_work_dir(model, batch, profile)
                rc = 1
                if not args.force and (wd / "database_tuning_record.json").exists():
                    chk = [sys.executable, HERE / "tvm_tune.py",
                           "--model", model, "--batch-size", batch,
                           "--recipe", owner, "--check-only"]
                    if args.trials_per_task:
                        chk += ["--trials-per-task", args.trials_per_task]
                    rc = run(chk)
                if rc == 0:
                    print(f"[tune] {model} profile={profile}: covered, skip",
                          flush=True)
                    continue
                cmd = [sys.executable, HERE / "tvm_tune.py",
                       "--model", model, "--batch-size", batch,
                       "--recipe", owner]
                if args.trials_per_task:
                    cmd += ["--trials-per-task", args.trials_per_task]
                if run(cmd) != 0:
                    sys.exit(f"[tune] failed for {model} profile={profile}")

        if "warm" in stages:
            tmp = Path(tempfile.mkdtemp(prefix="tvm_warm_"))
            for recipe in recipes:
                db_dir = tune_work_dir(model, batch,
                                       RECIPES[recipe]["db_profile"])
                cmd = [sys.executable, HERE / "tvm_victim.py",
                       "--model", model, "--batch-size", batch,
                       "--recipe", recipe, "--runs", 0, "--warmup", 0,
                       "--layers-csv", tmp / f"{model}_{recipe}.csv"]
                if (db_dir / "database_tuning_record.json").exists():
                    # without the db the warm call would cache a default-
                    # schedule .so (nodb) and the real compile would land
                    # inside the probe window during collect
                    cmd += ["--tvm-db", db_dir]
                elif RECIPES[recipe]["db_profile"] in owners:
                    sys.exit(f"[warm] {model} recipe={recipe}: database not "
                             f"found at {db_dir}; run --stage tune first")
                if run(cmd) != 0:
                    sys.exit(f"[warm] failed for {model} recipe={recipe}")

        if "collect" in stages:
            for recipe in recipes:
                if analyzed_dirs(recipe, model, batch) and not args.force:
                    print(f"[collect] {model} recipe={recipe}: analyzed run "
                          f"dir exists, skip (use --force to recollect)",
                          flush=True)
                    continue
                outdir = HERE / "output" / (
                    f"tvm_{recipe}_{model}_b{batch}_"
                    f"{time.strftime('%Y%m%d_%H%M%S')}")
                cmd = [sys.executable, HERE / "run_experiment.py",
                       "--engine", "tvm", "--tvm-recipe", recipe,
                       "--model", model, "--batch-size", batch,
                       "--victim-cores", DEFAULT_VICTIM_CORES,
                       "--victim-threads", DEFAULT_VICTIM_THREADS,
                       "--warmup", args.warmup, "--runs", args.runs,
                       "--outdir", outdir]
                if run(cmd) != 0:
                    sys.exit(f"[collect] failed for {model} recipe={recipe}")
                if run([sys.executable, HERE / "analyze_trace.py", outdir]) != 0:
                    sys.exit(f"[analyze] failed for {outdir}")

        if "analyze" in stages:
            for recipe in recipes:
                for d in run_dirs(recipe, model, batch):
                    if not (d / "probe_trace.csv").exists():
                        continue
                    if run([sys.executable, HERE / "analyze_trace.py", d]) != 0:
                        sys.exit(f"[analyze] failed for {d}")

    if "eval" in stages:
        pats = [str(HERE / "output" / f"tvm_{r}_{m}_b{MODEL_BATCHES[m]}_*")
                for m in models for r in recipes]
        if run([sys.executable, HERE / "eval_tvm_transfer.py", *pats]) != 0:
            sys.exit("[eval] failed")

    print("\npipeline done", flush=True)


if __name__ == "__main__":
    main()
