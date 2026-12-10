import argparse
from pathlib import Path

import numpy as np
import torch
import tvm
from tvm import relax
from tvm.runtime import load_module as tvm_load_module

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "compiled" / "default"
OP_TYPE = "conv2d"


def main() -> None:
    parser = argparse.ArgumentParser(description="TVM Conv2d benchmark")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--in_channels", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--out_channels", type=int, required=True)
    parser.add_argument("--kernel_size", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--padding", type=int, default=0)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--warm_up", type=int, default=2)
    parser.add_argument("--num_runs", type=int, default=3)
    parser.add_argument("--artifact_dir", type=str, default=str(DEFAULT_ARTIFACT_DIR))
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    lib_path = artifact_dir / f"{OP_TYPE}_{args.model_name}.so"
    params_path = artifact_dir / f"{OP_TYPE}_{args.model_name}_params.npz"
    if not lib_path.exists():
        raise FileNotFoundError(f"Library not found: {lib_path}")
    if not params_path.exists():
        raise FileNotFoundError(f"Params not found: {params_path}")

    lib = tvm_load_module(str(lib_path))
    device = tvm.cuda(0)
    vm = relax.VirtualMachine(lib, device)

    params_npz = np.load(params_path)
    params = [tvm.runtime.tensor(params_npz[f"p_{i}"], device)
          for i in range(len(params_npz))]

    data = np.random.randn(args.batch_size, args.in_channels, args.height, args.width).astype("float32")
    input_tensor = tvm.runtime.tensor(data, device=device)

    for _ in range(max(0, args.warm_up)):
        _ = vm["main"](input_tensor, *params)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("conv2d_main_loop_tvm")
    for _ in range(max(0, args.num_runs)):
        _ = vm["main"](input_tensor, *params)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


if __name__ == "__main__":
    main()
