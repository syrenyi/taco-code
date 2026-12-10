#!/usr/bin/env python3
"""Victim runner used under nsys (loads the prebuilt artifact, no compile).

Emits one NVTX range per inference: "{model}_{config}_run_{i}" — the
pipeline's NVTX filter pattern matches on "{model}_{config}_run_". Timing
per inference is written to data/timing/{config}_{model}.json.

NVTX via ctypes libnvToolsExt (pattern from dissecting/tvm_profile_runner.py,
proven on this box). Run pinned to cores 1-3 with 3 threads, matching the
tuning/deployment environment.
"""

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402


class NvtxRange:
    def __init__(self, name: str):
        self.name = name.encode("utf-8")
        self.lib = None

    def __enter__(self):
        try:
            self.lib = ctypes.cdll.LoadLibrary("libnvToolsExt.so")
            self.lib.nvtxRangePushA(self.name)
        except OSError:
            self.lib = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.lib is not None:
            self.lib.nvtxRangePop()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    label = args.config
    model = args.model
    batch = configs.MODEL_BATCHES[model]

    os.sched_setaffinity(0, configs.VICTIM_CPUS)
    for k, v in (("TVM_NUM_THREADS", str(configs.RUNTIME_THREADS)),
                 ("TVM_BIND_THREADS", "1"),
                 ("TVM_EXCLUDE_WORKER0", "0"),
                 ("OMP_NUM_THREADS", str(configs.RUNTIME_THREADS))):
        os.environ.setdefault(k, v)

    import numpy as np

    engine = configs.ENGINE[label]
    rng = np.random.RandomState(0)
    x_np = rng.randn(batch, 3, configs.INPUT_SIZE,
                     configs.INPUT_SIZE).astype("float32")

    if engine == "pytorch":
        import torch
        torch.set_num_threads(configs.RUNTIME_THREADS)
        import torchvision
        net = getattr(torchvision.models, model)(weights=None).eval()
        x = torch.from_numpy(x_np)

        def step():
            with torch.inference_mode():
                net(x)
    else:
        import tvm
        from tvm import relax
        from tvm.runtime import tensor as tvm_tensor
        so_path = configs.kernel_so(label, model)
        if not so_path.exists():
            sys.exit(f"missing prebuilt kernel {so_path}; run build_stage.py")
        rt_mod = tvm.runtime.load_module(str(so_path))
        vm = relax.VirtualMachine(rt_mod, tvm.cpu())
        x_t = tvm_tensor(x_np)

        def step():
            vm["main"](x_t)

    for _ in range(args.warmup):
        step()

    prefix = f"{model}_{label}"
    runs_ms = []
    windows_us = []
    t_pre0 = time.time_ns() // 1000
    time.sleep(1.0)
    t_pre1 = time.time_ns() // 1000
    pre_idle = [t_pre0, t_pre1]
    for i in range(args.runs):
        t0 = time.perf_counter()
        w0 = time.time_ns() // 1000
        with NvtxRange(f"{prefix}_run_{i}"):
            step()
        w1 = time.time_ns() // 1000
        runs_ms.append((time.perf_counter() - t0) * 1e3)
        windows_us.append([w0, w1])
        print(f"[{prefix}_run_{i}] {runs_ms[-1]:.1f} ms", flush=True)
    time.sleep(1.0)
    post_idle = [time.time_ns() // 1000, time.time_ns() // 1000 + 0]

    out = configs.timing_json(label, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": model, "config": label, "batch": batch,
        "engine": engine, "runs": args.runs,
        "runs_ms": [round(v, 2) for v in runs_ms],
        "mean_ms": round(sum(runs_ms) / len(runs_ms), 2),
        "windows_us": windows_us,
        "pre_idle_us": pre_idle, "post_idle_us": post_idle,
        "axis": configs.AXIS_DESCRIPTIONS[label],
    }, indent=2))
    print(json.dumps({"timing_file": str(out), "mean_ms":
                      round(sum(runs_ms) / len(runs_ms), 2)}))


if __name__ == "__main__":
    main()
