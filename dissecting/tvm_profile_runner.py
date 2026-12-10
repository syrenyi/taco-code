
import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np
import tvm


def to_device_ndarray(arr, dev):
    if hasattr(tvm, "nd"):
        return tvm.nd.array(arr, device=dev)
    return tvm.runtime.tensor(arr, dev)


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


def load_meta(case_dir: Path):
    return json.loads((case_dir / "meta.json").read_text())


def make_inputs(kind):
    if kind == "gemm":
        M = 128
        N = 128
        K = 128
        a = np.random.uniform(-1, 1, size=(M, K)).astype("float32")
        b = np.random.uniform(-1, 1, size=(K, N)).astype("float32")
        c = np.zeros((M, N), dtype="float32")
        return [a, b, c]
    BATCH = 1
    IH = 32
    IW = 32
    IC = 32
    OC = 32
    KH = 3
    KW = 3
    PAD_H = 1
    PAD_W = 1
    OH = IH + 2 * PAD_H - KH + 1
    OW = IW + 2 * PAD_W - KW + 1
    x = np.random.uniform(-1, 1, size=(BATCH, IH, IW, IC)).astype("float32")
    w = np.random.uniform(-1, 1, size=(KH, KW, IC, OC)).astype("float32")
    y = np.zeros((BATCH, OH, OW, OC), dtype="float32")
    return [x, w, y]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--kind", choices=["gemm", "conv2d"], required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--sleep-ms", type=float, default=0.0)
    parser.add_argument("--range-name", default="victim_region")
    args = parser.parse_args()

    case_dir = Path(args.case_dir)
    meta = load_meta(case_dir)
    mod = tvm.runtime.load_module(meta["module_path"])
    f = mod["main"]
    dev = tvm.cuda(0) if args.device == "cuda" else tvm.cpu(0)

    arrays = [to_device_ndarray(x, dev) for x in make_inputs(args.kind)]

    for _ in range(args.warmup):
        f(*arrays)
    if args.device == "cuda":
        dev.sync()

    with NvtxRange(args.range_name):
        for _ in range(args.repeat):
            f(*arrays)
            if args.sleep_ms > 0:
                time.sleep(args.sleep_ms / 1000.0)
    if args.device == "cuda":
        dev.sync()


if __name__ == "__main__":
    main()
