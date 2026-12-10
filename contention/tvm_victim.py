#!/usr/bin/env python3
"""TVM DNN victim: same contract as dnn_victim.py, but the model runs on TVM's
Relax VM (LLVM CPU backend) instead of PyTorch. Per-op timestamps come from
VM instrumentation (vm.set_instrument) instead of torch forward hooks; both use
epoch microseconds so the offline probe alignment is unchanged.

The compiled executable is cached as a .so keyed on (model, batch, input_size,
num_cores, tvm-db content hash, tvm version). This matters: torch.export +
TVM compilation take ~a minute of multicore CPU inside the victim process,
*before* the first warmup run - the analyzer would mistake that load for the
"idle" baseline. On a cache hit we load the .so directly (no torch import).

A TVM_NUM_THREADS preset in the environment always wins (setdefault).
"""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from tvm_recipes import RECIPES

HERE = Path(__file__).resolve().parent

MODELS = [
    "vgg11", "vgg16", "vgg19",
    "resnet18", "resnet34", "resnet50",
    "alexnet", "googlenet", "mobilenet_v2",
    "shufflenet_v2_x1_0", "squeezenet1_0",
]

# analyze_trace.py / eval_separability.py filter signatures on module == "Conv2d"
# (exact string), so op classification below must map conv kernels there.
def classify_op(symbol):
    s = symbol.lower()
    if "conv" in s:
        return "Conv2d"
    if "gemm" in s or "dense" in s or "matmul" in s:
        return "Linear"
    if "batch_norm" in s or "batchnorm" in s:
        return "BatchNorm2d"
    if "layer_norm" in s or "rms_norm" in s:
        return "LayerNorm"
    if "relu" in s:
        return "ReLU"
    if "max_pool" in s or "maxpool" in s:
        return "MaxPool2d"
    if "avg_pool" in s or "adaptive_avg" in s:
        return "AdaptiveAvgPool2d"
    if "add" in s:
        return "Add"
    if "cat" in s:
        return "Cat"
    return symbol


def now_us():
    return time.time_ns() // 1000


def db_fingerprint(tvm_db):
    """Content hash of the tuning database, so re-tuning invalidates the cache."""
    if not tvm_db:
        return "nodb"
    h = hashlib.md5()
    for name in ("database_workload.json", "database_tuning_record.json"):
        p = Path(tvm_db) / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:10]


def export_relax_module(model_name, batch_size, input_size):
    """torchvision model -> zero-pipelined Relax IRModule (no graph preproc =
    no tunable tasks)."""
    import torch
    import torchvision
    from torch.export import export as torch_export
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program

    torch_model = getattr(torchvision.models, model_name)(weights=None).eval()
    example = torch.randn(batch_size, 3, input_size, input_size, dtype=torch.float32)
    ep = torch_export(torch_model, args=(example,))
    mod = from_exported_program(ep)
    mod = relax.get_pipeline("zero")(mod)
    return mod, torch_model, example


def build_executable(model_name, batch_size, input_size, num_cores, tvm_db, so_path):
    """Compile (optionally applying a MetaSchedule database) and cache as .so."""
    import tvm
    from tvm import relax
    from tvm.target import Target

    mod, torch_model, example = export_relax_module(model_name, batch_size, input_size)

    target = Target(f"llvm -mcpu=cortex-a78ae -num-cores={num_cores}")
    if tvm_db:
        from tvm import meta_schedule as ms
        database = ms.database.JSONDatabase(work_dir=tvm_db)
        ex = ms.relax_integration.compile_relax(database, mod, target, {})
    else:
        ex = tvm.compile(mod, target=target)

    so_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = so_path.with_suffix(".so.tmp")
    ex.export_library(str(tmp))
    os.replace(tmp, so_path)
    return ex, torch_model, example


def verify_against_torch(vm, torch_model, model_name, batch_size, input_size):
    """One-shot numerical check with a fixed-seed input (build path only)."""
    import torch
    from tvm.runtime import tensor as tvm_tensor

    rng = np.random.RandomState(0)
    x_np = rng.randn(batch_size, 3, input_size, input_size).astype("float32")
    with torch.inference_mode():
        ref = torch_model(torch.from_numpy(x_np)).detach().numpy()
    res = vm["main"](tvm_tensor(x_np))
    out = res if hasattr(res, "numpy") else res[0]
    out = out.numpy()
    maxdiff = float(np.abs(out - ref).max())
    ok = np.allclose(out, ref, rtol=1e-4, atol=1e-5)
    print(f"verify[{model_name}]: maxdiff={maxdiff:.3e} allclose={ok}", flush=True)
    if not ok:
        raise SystemExit(f"numerical mismatch vs PyTorch (maxdiff={maxdiff:.3e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--torch-threads", type=int, default=3,
                    help="legacy mode: becomes both the LLVM -num-cores and "
                         "the default TVM_NUM_THREADS (ignored with --recipe)")
    ap.add_argument("--recipe", default=None, choices=sorted(RECIPES),
                    help="recipe from tvm_recipes.py: sets compile target "
                         "-num-cores and runtime TVM_NUM_THREADS")
    ap.add_argument("--layers-csv", required=True)
    ap.add_argument("--tvm-db", default=None,
                    help="MetaSchedule work_dir; if set, compiled with tuned schedules")
    ap.add_argument("--tvm-cache-dir", default=str(HERE / "output" / "tvm_cache"))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    recipe = RECIPES[args.recipe] if args.recipe else None
    target_cores = (recipe["target_cores"] if recipe
                    else args.torch_threads)
    runtime_threads = (recipe["runtime_threads"] if recipe
                       else args.torch_threads)

    # TVM's runtime thread pool (used by parallel loops in tuned schedules) is
    # sized from TVM_NUM_THREADS only, read at first launch - set it before
    # touching tvm. Recipe env vars (e.g. TVM_EXCLUDE_WORKER0) likewise. A
    # caller preset always wins (setdefault). Default (untuned) schedules
    # compile to serial loops and ignore the thread count.
    os.environ.setdefault("TVM_NUM_THREADS", str(runtime_threads))
    for k, v in (recipe or {}).get("env", {}).items():
        os.environ.setdefault(k, v)

    import tvm
    from tvm import relax

    dbtag = db_fingerprint(args.tvm_db)
    key = (f"{args.model}_b{args.batch_size}_i{args.input_size}"
           f"_c{target_cores}_{dbtag}_tvm{tvm.__version__}")
    so_path = Path(args.tvm_cache_dir) / f"{key}.so"

    t_setup0 = time.time()
    if not args.no_cache and so_path.exists():
        rt_mod = tvm.runtime.load_module(str(so_path))
        print(f"cache hit: {so_path.name}", flush=True)
        built = False
    else:
        rt_mod, torch_model, example = build_executable(
            args.model, args.batch_size, args.input_size,
            target_cores, args.tvm_db, so_path)
        print(f"compiled and cached -> {so_path.name}", flush=True)
        built = True
    print(f"setup: {time.time() - t_setup0:.1f} s", flush=True)

    dev = tvm.cpu()
    vm = relax.VirtualMachine(rt_mod, dev)

    if built:
        verify_against_torch(vm, torch_model, args.model,
                             args.batch_size, args.input_size)
        del torch_model, example

    from tvm.runtime import tensor as tvm_tensor
    x = tvm_tensor(
        np.random.randn(args.batch_size, 3, args.input_size,
                        args.input_size).astype("float32"))

    # Per-op ground truth via VM instrumentation. The callback fires around
    # every Call instruction with before_run True/False; returning None means
    # kNoOp (run normally). "main" itself and vm.builtin.* infrastructure
    # calls (alloc/match_shape/...) are excluded - the former keeps the run
    # boundary Python-timed like dnn_victim, the latter mirrors its leaf-module
    # semantics (no allocator noise rows).
    records = []   # (layer_idx, symbol, start_us, end_us)
    open_ops = []  # stack of (layer_idx, symbol, start_us)

    def instrument(func, func_symbol, before_run, ret_value, *func_args):
        if func_symbol == "main" or func_symbol.startswith("vm.builtin."):
            return None
        if before_run:
            open_ops.append((len(records) + len(open_ops), func_symbol, now_us()))
        else:
            idx, symbol, start = open_ops.pop()
            records.append((idx, symbol, start, now_us()))
        return None

    vm.set_instrument(instrument)

    csv_file = open(args.layers_csv, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["type", "run_idx", "layer_idx", "module", "name",
                     "start_us", "end_us", "dur_us"])

    def run_once(run_type, run_idx):
        records.clear()
        open_ops.clear()
        t0 = now_us()
        vm["main"](x)
        t1 = now_us()
        # Drain anything unpaired (defensive; VM calls are sequential).
        while open_ops:
            idx, symbol, start = open_ops.pop()
            records.append((idx, symbol, start, now_us()))
        writer.writerow([run_type, run_idx, "", "__run__", f"{args.model}",
                         t0, t1, t1 - t0])
        for idx, symbol, s, e in records:
            writer.writerow([run_type, run_idx, idx,
                             classify_op(symbol), symbol, s, e, e - s])
        csv_file.flush()
        return t1 - t0

    for i in range(args.warmup):
        dur = run_once("warmup", i)
        print(f"warmup {i}: {dur/1e6:.3f} s", flush=True)
    for i in range(args.runs):
        dur = run_once("timed", i)
        print(f"timed {i}: {dur/1e6:.3f} s", flush=True)

    csv_file.close()
    n_ops = len(records)
    print(f"layer ground truth written to {args.layers_csv} "
          f"({n_ops} VM ops/run, recipe={args.recipe}, "
          f"target_cores={target_cores}, "
          f"runtime_threads={os.environ.get('TVM_NUM_THREADS')}, "
          f"tvm-db={dbtag})", flush=True)


if __name__ == "__main__":
    main()
