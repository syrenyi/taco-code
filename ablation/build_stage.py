#!/usr/bin/env python3
"""Compile one ablation config's module to a cached .so (outside nsys).

Every build is numerically verified once against PyTorch (fixed seed) so a
broken ablated schedule can't silently produce garbage trajectories.

Usage:
    conda run -n dnnmc3 python build_stage.py --model resnet34 --config tvmfull
    conda run -n dnnmc3 python build_stage.py --model resnet34 --all
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402


def bootstrap():
    os.sched_setaffinity(0, configs.VICTIM_CPUS)
    for k, v in (("TVM_NUM_THREADS", str(configs.RUNTIME_THREADS)),
                 ("TVM_BIND_THREADS", "1"),
                 ("TVM_EXCLUDE_WORKER0", "0"),
                 ("OMP_NUM_THREADS", str(configs.RUNTIME_THREADS))):
        os.environ.setdefault(k, v)


def build_one(model, label, force=False):
    import numpy as np
    import tvm
    from tvm import relax
    from tvm.target import Target
    from tvm.runtime import tensor as tvm_tensor

    so_path = configs.kernel_so(label, model)
    so_path.parent.mkdir(parents=True, exist_ok=True)
    if so_path.exists() and not force:
        print(f"[{label}] cache hit {so_path.name}")
        return

    batch = configs.MODEL_BATCHES[model]
    target = Target(configs.TVM_TARGET)
    mod, torch_model, _ = configs.export_module(
        model, batch, configs.INPUT_SIZE,
        fusion=(label != "tvmnofusion"))

    t0 = time.time()
    if label == "tvmnokernelsel":
        ex = tvm.compile(mod, target=target)
        db_note = "no database (default schedules)"
    else:
        from tvm import meta_schedule as ms
        db_dir = configs.tune_dir(model, label)
        if not (db_dir / "database_tuning_record.json").exists():
            sys.exit(f"[{label}] tuning database missing: {db_dir} "
                     f"(run tune_ablation.py first)")
        database = ms.database.JSONDatabase(work_dir=str(db_dir))
        ex = ms.relax_integration.compile_relax(database, mod, target, {})
        db_note = str(db_dir)
    build_s = time.time() - t0

    # numerical verification against PyTorch (fixed seed)
    import torch
    rng = np.random.RandomState(0)
    x_np = rng.randn(batch, 3, configs.INPUT_SIZE,
                     configs.INPUT_SIZE).astype("float32")
    with torch.inference_mode():
        ref = torch_model(torch.from_numpy(x_np)).detach().numpy()
    tmp = so_path.with_name(so_path.stem + ".tmp.so")
    ex.export_library(str(tmp))
    vm = relax.VirtualMachine(tvm.runtime.load_module(str(tmp)), tvm.cpu())
    res = vm["main"](tvm_tensor(x_np))
    out = res if hasattr(res, "numpy") else res[0]
    out = out.numpy()
    maxdiff = float(np.abs(out - ref).max())
    ok = bool(np.allclose(out, ref, rtol=1e-3, atol=1e-3))
    if not ok:
        tmp.unlink(missing_ok=True)
        sys.exit(f"[{label}] NUMERICAL MISMATCH vs PyTorch "
                 f"(maxdiff={maxdiff:.3e})")
    os.replace(tmp, so_path)
    print(f"[{label}] built in {build_s:.0f}s, verify maxdiff={maxdiff:.3e} "
          f"-> {so_path.name}", flush=True)
    (so_path.with_suffix(".meta.json")).write_text(json.dumps({
        "model": model, "config": label, "batch": batch,
        "tvm_version": configs.TVM_VERSION, "target": configs.TVM_TARGET,
        "database": db_note, "build_s": round(build_s, 1),
        "verify_maxdiff": maxdiff,
        "axis": configs.AXIS_DESCRIPTIONS[label],
    }, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="resnet34",
                    choices=sorted(configs.MODEL_BATCHES))
    ap.add_argument("--config", default=None, choices=configs.CONFIG_LABELS)
    ap.add_argument("--all", action="store_true",
                    help="build every non-pytorch config")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.all:
        targets = [c for c in configs.CONFIG_LABELS
                   if configs.ENGINE[c] == "tvm"]
    else:
        if not args.config or args.config == "pytorch":
            ap.error("pytorch needs no build; use --config or --all")
        targets = [args.config]

    bootstrap()
    for label in targets:
        build_one(args.model, label, force=args.force)


if __name__ == "__main__":
    main()
