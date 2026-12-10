#!/usr/bin/env python3
"""Formal TVM probe-trace collection for the attack-model transfer set.

TVM twin of collect_pytorch_trace.py: same formal protocol (probe copy/8MB on
core 0, victim pinned to cores 1-3), same per-model merged CSV, same round
segmentation and resume logic (imported, not duplicated). The only difference
is the victim engine:

    run_experiment.py --engine tvm --tvm-recipe <fast|quiet> ...

Each (recipe, model) lands in output/tvm_<recipe>_trace/<network>_probe_trace.csv
so prepare_sca_data.py --input-dir can consume one recipe at a time. Recipes
share the tuned database and cached .so (quiet reuses fast's schedules; only
runtime TVM_NUM_THREADS differs), so no tuning step is needed here.

Usage:
    conda run -n dnnmc3 python collect_tvm_trace.py                      # fast+quiet, vgg16+resnet18
    conda run -n dnnmc3 python collect_tvm_trace.py --recipes fast --runs 5
"""

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

from collect_pytorch_trace import LABEL_NETWORK, collection_complete, merge_raw_dir
from run_experiment import PROBE_BIN, system_state
from tvm_recipes import (
    DEFAULT_VICTIM_CORES,
    DEFAULT_VICTIM_THREADS,
    MODEL_BATCHES,
    RECIPES,
    tune_work_dir,
)

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="vgg16,resnet18",
                    help="comma-separated torchvision model names (default: %(default)s)")
    ap.add_argument("--recipes", default="fast,quiet",
                    help="comma-separated tvm_recipes recipes (default: %(default)s)")
    ap.add_argument("--runs", type=int, default=200,
                    help="formal timed rounds per model (default: %(default)s)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--victim-cores", default=DEFAULT_VICTIM_CORES)
    ap.add_argument("--victim-threads", type=int, default=DEFAULT_VICTIM_THREADS)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-collect models whose CSV already looks complete")
    ap.add_argument("--allow-unlocked", action="store_true",
                    help="proceed even if CPU clocks are not locked")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
    unknown_models = [m for m in models if m not in LABEL_NETWORK]
    unknown_recipes = [r for r in recipes if r not in RECIPES]
    if unknown_models:
        sys.exit(f"unknown models {unknown_models}; valid: {sorted(LABEL_NETWORK)}")
    if unknown_recipes:
        sys.exit(f"unknown recipes {unknown_recipes}; valid: {sorted(RECIPES)}")

    if not PROBE_BIN.exists():
        sys.exit(f"probe binary not found at {PROBE_BIN}; build it with "
                 f"`cmake -S probe -B probe/build && cmake --build probe/build`")

    state = system_state()
    if state.get("clocks_locked") is False and not args.allow_unlocked:
        sys.exit("CPU 时钟未锁定（DVFS 漂移会污染训练集）；请先执行: "
                 "sudo contention/setup_system.sh（或 --allow-unlocked 强制继续）")

    failures = 0
    for recipe in recipes:
        out_root = HERE / "output" / f"tvm_{recipe}_trace"
        raw_root = out_root / "raw"
        out_root.mkdir(parents=True, exist_ok=True)
        print(f"\n=== recipe {recipe}: {args.runs} timed rounds x {len(models)} "
              f"model(s) -> {out_root} ===", flush=True)

        summary = []
        for m in models:
            network = LABEL_NETWORK[m]
            out_csv = out_root / f"{network}_probe_trace.csv"
            if (out_csv.exists() and not args.overwrite
                    and collection_complete(out_csv, network, args.runs)):
                print(f"[{recipe}/{m}] {out_csv.name} already complete, skipping",
                      flush=True)
                summary.append((m, "skipped", None))
                continue

            db_dir = tune_work_dir(m, MODEL_BATCHES[m], RECIPES[recipe]["db_profile"])
            if not db_dir.exists():
                print(f"[{recipe}/{m}] tuned db missing at {db_dir}; run tvm_tune "
                      f"first, skipped", flush=True)
                summary.append((m, "NO_DB", None))
                failures += 1
                continue

            raw_dir = raw_root / f"{m}_b{MODEL_BATCHES[m]}_{time.strftime('%Y%m%d_%H%M%S')}"
            cmd = [
                sys.executable, str(HERE / "run_experiment.py"),
                "--engine", "tvm",
                "--tvm-recipe", recipe,
                "--model", m,
                "--batch-size", str(MODEL_BATCHES[m]),
                "--warmup", str(args.warmup),
                "--runs", str(args.runs),
                "--victim-cores", args.victim_cores,
                "--victim-threads", str(args.victim_threads),
                "--outdir", str(raw_dir),
            ]
            t0 = time.time()
            print(f"[{recipe}/{m}] collecting -> {raw_dir}", flush=True)
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                print(f"[{recipe}/{m}] run_experiment failed with rc={rc}, "
                      f"no CSV written", flush=True)
                summary.append((m, "FAILED", None))
                failures += 1
                continue

            try:
                counts = merge_raw_dir(raw_dir, out_csv, network, args.runs)
            except RuntimeError as exc:
                print(f"[{recipe}/{m}] merge failed: {exc}", flush=True)
                summary.append((m, "FAILED", None))
                failures += 1
                continue

            empty = sum(1 for c in counts if c == 0)
            print(f"[{recipe}/{m}] {out_csv.name}: {len(counts)} rounds, "
                  f"samples/round min={min(counts)} "
                  f"median={statistics.median(counts):.0f} max={max(counts)} "
                  f"empty={empty} ({time.time() - t0:.0f}s)", flush=True)
            summary.append((m, "ok" if empty == 0 else "EMPTY_ROUNDS", counts))

        print(f"\n=== recipe {recipe} collection summary ===", flush=True)
        for m, status, counts in summary:
            if counts is None:
                print(f"{m:22s} {status}")
            else:
                print(f"{m:22s} {status:12s} rounds={len(counts)} "
                      f"samples/round min={min(counts)} "
                      f"median={statistics.median(counts):.0f}")
        failures += sum(1 for _, s, _ in summary if s not in ("ok", "skipped"))

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
