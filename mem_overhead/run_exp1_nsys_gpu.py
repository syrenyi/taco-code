#!/usr/bin/env python3
"""Exp1: extra memory of nsys trace collection (GPU pipeline) vs a normal run.

A/B per network, script and arguments identical, only the wrapper differs:
  baseline: python src/network/tvm/<net>_tvm.py --num_runs 30 --warm_up 10 ...
  nsys:     nsys profile --trace=nvtx,cuda --soc-metrics=true \
              --soc-metrics-set=file:dram.config --soc-metrics-frequency=100000
            (same recipe as network_profiling._prepare_command, 30 runs)

step0 first rebuilds the GPU .so artifacts (src/network/tvm/compiled is
currently empty) via compile_all_tvm.py -- one monitored run per model, which
doubles as the GPU-side ".so compilation memory" measurement (exp0).

Phase 'ab' must run as root (nsys soc-metrics requires it, same as
network_profiling.py). Phase 'compile' runs fine as a normal user.

Usage:
    conda run -n dnnmc3 python mem_overhead/run_exp1_nsys_gpu.py --phase compile
    sudo $(which conda) run -n dnnmc3 python mem_overhead/run_exp1_nsys_gpu.py --phase ab
    # or --phase all (as root; artifacts/results are chowned back at the end)
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "mem_overhead"))

import network_profiling as npf  # noqa: E402  (repo root on sys.path above)
from mem_monitor import run_monitored  # noqa: E402

MODELS = ["vgg11", "vgg16", "vgg19", "resnet18", "resnet34", "resnet50",
          "alexnet", "googlenet", "mobilenet_v2", "shufflenet_v2_x1_0",
          "squeezenet1_0"]
TVM_PASS = "all"  # mirrors the existing net-reports/tvm/all/ formal traces
NUM_RUNS = 30
WARM_UP = 10
RESULTS = REPO / "mem_overhead" / "results"
MONITOR = REPO / "mem_overhead" / "mem_monitor.py"
PYTHON = npf.PYTHON_EXECUTABLE
NSYS = npf.NSYS_EXECUTABLE


def spec_of(name):
    for spec in npf.NETWORK_SPECS:
        if spec["name"] == name:
            return spec
    raise KeyError(name)


def child_env():
    pp = npf._resolve_pythonpath()
    env = dict(os.environ)
    env["PYTHONPATH"] = pp
    return env


def monitored(cmd, out_dir, interval_ms, tags, meta):
    env = child_env()
    full_cmd = [sys.executable, str(MONITOR),
                "--interval-ms", str(interval_ms),
                "--out", str(out_dir)]
    for name, pattern in tags:
        full_cmd += ["--tag", f"{name}={pattern}"]
    full_cmd += ["--"] + cmd
    rc = subprocess.run(full_cmd, env=env).returncode
    meta = dict(meta)
    meta["command"] = cmd
    with open(pathlib.Path(out_dir) / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return rc


def chown_back(paths):
    """Running under sudo: hand root-owned outputs back to the invoking user."""
    sudo_uid = os.environ.get("SUDO_UID")
    if not sudo_uid:
        return
    uid, gid = int(sudo_uid), int(os.environ.get("SUDO_GID", sudo_uid))
    for p in paths:
        p = pathlib.Path(p)
        if not p.exists():
            continue
        for f in ([p] + list(p.rglob("*")) if p.is_dir() else [p]):
            try:
                os.chown(f, uid, gid)
            except OSError:
                pass


def phase_compile():
    script = REPO / "src/network/tvm/compile_all_tvm.py"
    out_root = RESULTS / "exp0_gpu_compile"
    for name in MODELS:
        lib, params = npf._resolve_tvm_artifacts(spec_of(name), pass_name=TVM_PASS)
        if lib.exists() and params.exists():
            print(f"[exp0] {name}: artifacts already exist, skipping")
            continue
        print(f"[exp0] compiling {name} (GPU target) under monitor ...")
        cmd = [PYTHON, str(script), "--networks", name,
               "--batch_size", "1", "--input_size", "224", "--pass", TVM_PASS]
        rc = monitored(cmd, out_root / name, interval_ms=200,
                       tags=[("compiler", r"compile_all_tvm\.py")],
                       meta={"exp": "exp0_gpu_compile", "model": name})
        if rc != 0:
            print(f"[exp0] WARNING: compile rc={rc} for {name}", file=sys.stderr)
    sizes = {}
    for name in MODELS:
        lib, params = npf._resolve_tvm_artifacts(spec_of(name), pass_name=TVM_PASS)
        if lib.exists():
            sizes[name] = {
                "so_bytes": lib.stat().st_size,
                "params_bytes": params.stat().st_size if params.exists() else None,
            }
    with open(out_root / "artifact_sizes.json", "w") as f:
        json.dump(sizes, f, indent=2)
    chown_back([out_root, npf.TVM_COMPILED_DIR])
    print("[exp0] done")


def victim_args(spec):
    lib, params = npf._resolve_tvm_artifacts(spec, pass_name=TVM_PASS)
    if not lib.exists() or not params.exists():
        raise SystemExit(f"missing GPU artifacts for {spec['name']}: {lib}")
    return (lib, params,
            ["--batch_size", str(spec.get("batch_size", 1)),
             "--input_size", str(spec.get("input_size", 224)),
             "--num_runs", str(NUM_RUNS),
             "--warm_up", str(WARM_UP),
             "--device", "cuda",
             "--compiled_lib_path", str(lib),
             "--compiled_params_path", str(params)])


def phase_ab():
    if os.geteuid() != 0:
        raise SystemExit("phase 'ab' needs root (nsys soc-metrics): rerun under sudo")
    out_root = RESULTS / "exp1"
    out_root.mkdir(parents=True, exist_ok=True)
    dram_config = REPO / "dram.config"
    pp = npf._resolve_pythonpath()
    # nsys rule first: the nsys root process embeds the victim command in its
    # own cmdline, so it must be claimed by the nsys rule before victim's
    tags = [("nsys", r"nsys"), ("victim", r"_tvm\.py")]

    for name in MODELS:
        spec = spec_of(name)
        script = str(REPO / spec["scripts"]["tvm"])
        lib, params, tail = victim_args(spec)

        # --- A: normal run (no nsys) ---
        print(f"\n[exp1] {name}: baseline (no nsys) ...")
        cmd = [PYTHON, script] + tail
        rc = monitored(cmd, out_root / f"{name}_baseline", interval_ms=100,
                       tags=tags, meta={"exp": "exp1", "model": name,
                                        "variant": "baseline"})
        if rc != 0:
            print(f"[exp1] WARNING baseline rc={rc}", file=sys.stderr)

        # --- B: nsys-wrapped run (identical script/args) ---
        print(f"[exp1] {name}: nsys profile ...")
        run_dir = out_root / f"{name}_nsys"
        report = run_dir / "report" / f"{name}_nsys"
        report.parent.mkdir(parents=True, exist_ok=True)
        cmd = [NSYS, "profile",
               "--trace=nvtx,cuda",
               "--soc-metrics=true",
               f"--soc-metrics-set=file:{dram_config}",
               "--soc-metrics-frequency=100000",
               "-o", str(report),
               "-f", "true",
               "/usr/bin/env", f"PYTHONPATH={pp}", PYTHON, script] + tail
        rc = monitored(cmd, run_dir, interval_ms=100, tags=tags,
                       meta={"exp": "exp1", "model": name, "variant": "nsys"})
        rep_file = pathlib.Path(str(report) + ".nsys-rep")
        meta_extra = {"nsys_rep_bytes": rep_file.stat().st_size
                      if rep_file.exists() else None}
        meta_path = run_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.update(meta_extra)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        if rc != 0:
            print(f"[exp1] WARNING nsys rc={rc}", file=sys.stderr)

    chown_back([out_root])
    print("\n[exp1] done")


def main():
    global MODELS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["compile", "ab", "all"], default="all")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="comma-separated subset of " + ",".join(MODELS))
    args = ap.parse_args()
    MODELS = [m for m in args.models.split(",") if m] or MODELS

    if args.phase in ("compile", "all"):
        phase_compile()
    if args.phase in ("ab", "all"):
        phase_ab()


if __name__ == "__main__":
    main()
