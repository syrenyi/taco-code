#!/usr/bin/env python3
"""Experiment driver: launch the bandwidth probe on one core and the DNN victim on
the remaining cores, keep both running concurrently (no IPC - alignment happens
offline via epoch-microsecond timestamps, mirroring the MC3 methodology), then
stop the probe and dump a config.json describing the run.

Layout: probe -> core 0 (1 thread), victim -> every other online core
(auto-detected: cores 1-3 in 15W mode, cores 1-5 in 20W mode after
`sudo contention/setup_system.sh`). An idle window before/after the victim
gives a clean no-contention baseline in the trace.

Usage:
    conda run -n dnnmc3 python run_experiment.py --model vgg16 --runs 5
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE_BIN = HERE / "probe" / "build" / "probe"
GPU_PROBE_BIN = Path.home() / "cuda_samples" / "1_Utilities" / "bandwidthTest" / "bandwidthTest"


def online_cpus():
    cpus = []
    for part in open("/sys/devices/system/cpu/online").read().strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus += list(range(int(a), int(b) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def fmt_cores(cpus):
    cpus = sorted(cpus)
    if len(cpus) > 1 and cpus == list(range(cpus[0], cpus[-1] + 1)):
        return f"{cpus[0]}-{cpus[-1]}"
    return ",".join(str(c) for c in cpus)


def system_state():
    """Capture the system state the experiment runs under (traceability)."""
    state = {"online_cpus": fmt_cores(online_cpus())}
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5)
        state["power_mode"] = out.stdout.splitlines()[0] if out.stdout.strip() else None
    except Exception:
        state["power_mode"] = None
    try:
        base = "/sys/devices/system/cpu/cpu0/cpufreq"
        fmin = int(open(f"{base}/scaling_min_freq").read())
        fmax = int(open(f"{base}/scaling_max_freq").read())
        state["cpu0_min_freq_khz"] = fmin
        state["cpu0_max_freq_khz"] = fmax
        state["cpu0_governor"] = open(f"{base}/scaling_governor").read().strip()
        state["clocks_locked"] = fmin == fmax
    except Exception:
        state["clocks_locked"] = None
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="vgg16")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--engine", default="torch", choices=["torch", "tvm"],
                    help="victim backend: dnn_victim.py (PyTorch) or tvm_victim.py (Relax VM)")
    ap.add_argument("--tvm-db", default=None,
                    help="engine=tvm only: MetaSchedule work_dir to compile with tuned schedules")
    ap.add_argument("--tvm-recipe", default=None,
                    help="engine=tvm only: recipe from tvm_recipes.py (fast/quiet/...); "
                         "sets runtime TVM_NUM_THREADS, compile target cores and the "
                         "output dir prefix; --tvm-db defaults to the recipe's work_dir")
    ap.add_argument("--victim-threads", type=int, default=None,
                    help="torch threads for the victim (default: every online core except the probe core)")
    ap.add_argument("--victim-cores", default=None,
                    help="taskset spec for the victim (default: every online core except the probe core)")
    ap.add_argument("--probe-mode", default="copy", choices=["read", "write", "copy"])
    ap.add_argument("--probe-buffer-mb", type=int, default=8)
    ap.add_argument("--probe-core", type=int, default=0)
    ap.add_argument("--idle-before", type=float, default=1.0,
                    help="probe-only idle window before the victim starts (s)")
    ap.add_argument("--idle-after", type=float, default=1.0,
                    help="probe-only idle window after the victim exits (s)")
    ap.add_argument("--gpu-probe", action="store_true",
                    help="also launch the GPU receiver if its binary exists")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--no-probe", action="store_true",
                    help="baseline mode: skip the probe process entirely (used "
                         "for memory-overhead A/B; protocol is otherwise "
                         "unchanged, including the idle windows)")
    args = ap.parse_args()

    if not PROBE_BIN.exists():
        sys.exit(f"probe binary not found at {PROBE_BIN}; build it with "
                 f"`cmake -S probe -B probe/build && cmake --build probe/build`")

    recipe = None
    if args.tvm_recipe:
        if args.engine != "tvm":
            sys.exit("--tvm-recipe requires --engine tvm")
        from tvm_recipes import RECIPES, tune_work_dir
        recipe = RECIPES[args.tvm_recipe]
        recipe_name = args.tvm_recipe
        if not args.tvm_db:
            db_dir = tune_work_dir(args.model, args.batch_size,
                                   recipe["db_profile"])
            if not (db_dir / "database_tuning_record.json").exists():
                sys.exit(f"recipe database not found: {db_dir}\n"
                         f"run tuning first, e.g. tvm_tune.py --model "
                         f"{args.model} --recipe {recipe_name}")
            args.tvm_db = str(db_dir)

    # Core layout: the probe owns --probe-core, the victim gets every other
    # online core (4 cores online in 15W mode, 6 in 20W mode).
    victim_cpu_list = [c for c in online_cpus() if c != args.probe_core]
    victim_cores = args.victim_cores or fmt_cores(victim_cpu_list)
    victim_threads = args.victim_threads or len(victim_cpu_list)

    sysinfo = system_state()
    if sysinfo.get("clocks_locked") is False:
        print("⚠ CPU 时钟未锁定（DVFS 漂移会削弱层签名跨 run 稳定性）"
              "；建议先执行: sudo contention/setup_system.sh")

    outdir = Path(args.outdir) if args.outdir else (
        HERE / "output" / (
            (f"tvm_{args.tvm_recipe}_{args.model}_b{args.batch_size}"
             if args.tvm_recipe else f"{args.model}_b{args.batch_size}")
            + f"_{time.strftime('%Y%m%d_%H%M%S')}"))
    outdir.mkdir(parents=True, exist_ok=True)

    # --- probe: single thread pinned to its own core, runs until SIGTERM ---
    probe = None
    probe_out = probe_err = None
    if not args.no_probe:
        probe_cmd = [
            "taskset", "-c", str(args.probe_core), str(PROBE_BIN),
            args.probe_mode, "1", str(args.probe_buffer_mb << 20), "1000000", "8", "0",
        ]
        probe_env = {**os.environ, "OMP_NUM_THREADS": "1"}
        probe_out = open(outdir / "probe_trace.csv", "w")
        probe_err = open(outdir / "probe_stderr.log", "w")
        probe = subprocess.Popen(probe_cmd, stdout=probe_out, stderr=probe_err, env=probe_env)

    # --- optional GPU receiver (binary is normally not built on this box) ---
    gpu_probe = None
    if args.gpu_probe:
        if GPU_PROBE_BIN.exists():
            gpu_cmd = ["taskset", "-c", str(args.probe_core), str(GPU_PROBE_BIN),
                       "--start=16777216", "--end=16777216", "--increment=16777216",
                       "--mode=range", "--iteration=1000000"]
            gpu_out = open(outdir / "gpu_probe_trace.raw", "w")
            gpu_probe = subprocess.Popen(gpu_cmd, stdout=gpu_out)
        else:
            print(f"GPU probe binary not found at {GPU_PROBE_BIN}, skipping")

    t_start = time.time()
    time.sleep(args.idle_before)

    # --- victim: DNN inference pinned to the remaining cores ---
    victim_script = HERE / ("tvm_victim.py" if args.engine == "tvm" else "dnn_victim.py")
    victim_cmd = [
        "taskset", "-c", victim_cores, sys.executable, str(victim_script),
        "--model", args.model,
        "--batch-size", str(args.batch_size),
        "--input-size", str(args.input_size),
        "--warmup", str(args.warmup),
        "--runs", str(args.runs),
        "--torch-threads", str(victim_threads),
        "--layers-csv", str(outdir / "layers.csv"),
    ]
    if args.engine == "tvm" and args.tvm_db:
        victim_cmd += ["--tvm-db", args.tvm_db]
    if args.engine == "tvm" and args.tvm_recipe:
        victim_cmd += ["--recipe", args.tvm_recipe]
    victim_env = {**os.environ, "OMP_NUM_THREADS": str(victim_threads)}
    if recipe:
        # setdefault so an external preset in the parent environment wins
        victim_env.setdefault("TVM_NUM_THREADS", str(recipe["runtime_threads"]))
        for k, v in recipe.get("env", {}).items():
            victim_env.setdefault(k, v)
    victim_rc = subprocess.run(victim_cmd, env=victim_env).returncode

    time.sleep(args.idle_after)
    t_end = time.time()

    if probe is not None:
        probe.send_signal(signal.SIGTERM)
        probe.wait()
        probe_out.close()
        probe_err.close()
    if gpu_probe is not None:
        gpu_probe.send_signal(signal.SIGTERM)
        gpu_probe.wait()

    config = {
        "model": args.model,
        "batch_size": args.batch_size,
        "input_size": args.input_size,
        "warmup": args.warmup,
        "runs": args.runs,
        "engine": args.engine,
        "tvm_db": args.tvm_db,
        "tvm_recipe": args.tvm_recipe,
        "tvm_runtime_threads": recipe["runtime_threads"] if recipe else None,
        "tvm_target_cores": recipe["target_cores"] if recipe else None,
        "victim_threads": victim_threads,
        "victim_cores": victim_cores,
        "system": sysinfo,
        "no_probe": args.no_probe,
        "probe_mode": args.probe_mode,
        "probe_buffer_bytes": args.probe_buffer_mb << 20,
        "probe_core": args.probe_core,
        "idle_before_s": args.idle_before,
        "idle_after_s": args.idle_after,
        "gpu_probe": gpu_probe is not None,
        "victim_rc": victim_rc,
        "wall_time_s": round(t_end - t_start, 3),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(outdir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    if victim_rc != 0:
        sys.exit(f"victim failed with rc={victim_rc}")
    print(f"experiment done -> {outdir}")
    print(f"next: conda run -n dnnmc3 python analyze_trace.py {outdir}")


if __name__ == "__main__":
    main()
