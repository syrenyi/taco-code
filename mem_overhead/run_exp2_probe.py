#!/usr/bin/env python3
"""Exp2: extra memory of probe-based trace collection vs a normal run.

A/B per (model, engine), driven through run_experiment.py so the protocol is
identical on both sides (core pinning, idle windows, outdir contents):
  baseline: run_experiment.py --no-probe  (the only difference)
  probe:    run_experiment.py             (default: probe on core 0)

TVM victims are warmed first (tvm_victim.py --runs 0 --warmup 0) so both
sides hit the .so cache and the compile step never pollutes the RSS.

Usage:
    conda run -n dnnmc3 python mem_overhead/run_exp2_probe.py
"""

import argparse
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
ENGINES = ["torch", "tvm"]
RUNS = 30
WARMUP = 3
RESULTS = REPO / "mem_overhead" / "results" / "exp2"
MONITOR = REPO / "mem_overhead" / "mem_monitor.py"
RUN_EXPERIMENT = REPO / "contention" / "run_experiment.py"
TVM_VICTIM = REPO / "contention" / "tvm_victim.py"


def check_clocks():
    base = "/sys/devices/system/cpu/cpu0/cpufreq"
    try:
        locked = (int(open(f"{base}/scaling_min_freq").read())
                  == int(open(f"{base}/scaling_max_freq").read()))
    except OSError:
        locked = None
    if locked is False:
        print("⚠ CPU 时钟未锁定（对内存测量无影响，但如需复用该 run 的带宽数据请先 "
              "sudo contention/setup_system.sh）")


def warm_tvm_cache(model, batch):
    """Ensure the tvm_victim .so cache is hot (compile outside the A/B runs).

    Mirrors run_experiment.py's --tvm-recipe resolution: the recipe alone does
    not select the database, --tvm-db must point at the fast work_dir or the
    cache key diverges (nodb .so) and the A/B victims would compile in-run.
    """
    print(f"[exp2] warming TVM .so cache for {model} b{batch} ...")
    db = tune_work_dir(model, batch, "fast")
    if not (db / "database_tuning_record.json").exists():
        raise SystemExit(f"fast DB missing for {model}: {db}")
    (RESULTS / ".warm").mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(TVM_VICTIM),
           "--model", model, "--batch-size", str(batch), "--input-size", "224",
           "--warmup", "0", "--runs", "0", "--torch-threads", "3",
           "--recipe", "fast", "--tvm-db", str(db),
           "--layers-csv", str(RESULTS / ".warm" / f"{model}_layers.csv")]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise SystemExit(f"cache warm-up failed for {model} (rc={rc})")


def run_pair(model, batch, engine, variant):
    run_dir = RESULTS / f"{model}_{engine}_{variant}"
    cmd = [sys.executable, str(MONITOR),
           "--interval-ms", "250",
           "--tag", r"victim=dnn_victim\.py|tvm_victim\.py",
           "--tag", r"probe=probe/build/probe",
           "--out", str(run_dir / "mon"),
           "--",
           sys.executable, str(RUN_EXPERIMENT),
           "--model", model, "--batch-size", str(batch),
           "--runs", str(RUNS), "--warmup", str(WARMUP),
           "--engine", engine,
           "--outdir", str(run_dir / "raw")]
    if engine == "tvm":
        cmd += ["--tvm-recipe", "fast"]
    if variant == "baseline":
        cmd += ["--no-probe"]
    print(f"[exp2] {model}/{engine}/{variant} ...")
    rc = subprocess.run(cmd).returncode
    meta = {"exp": "exp2", "model": model, "engine": engine,
            "variant": variant, "batch": batch, "runs": RUNS, "rc": rc}
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    if rc != 0:
        print(f"[exp2] WARNING rc={rc} for {model}/{engine}/{variant}",
              file=sys.stderr)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--skip-warm", action="store_true",
                    help="skip the TVM .so cache warm-up")
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]
    engines = [e for e in args.engines.split(",") if e]

    check_clocks()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if "tvm" in engines and not args.skip_warm:
        for m in models:
            warm_tvm_cache(m, MODEL_BATCHES.get(m, 1))

    for m in models:
        batch = MODEL_BATCHES.get(m, 1)
        for engine in engines:
            run_pair(m, batch, engine, "baseline")
            run_pair(m, batch, engine, "probe")
    print("\n[exp2] done")


if __name__ == "__main__":
    main()
