import argparse
import pathlib
from typing import Optional, Tuple

import numpy as np
import torch
import tvm
from tvm import relax
from tvm.runtime import load_module as tvm_load_module

InputShape = Tuple[int, int, int]
DEFAULT_COMPILED_DIR = pathlib.Path(__file__).resolve().parent / "compiled"


def _ensure_cuda(device: str) -> torch.device:
    if not device.startswith("cuda"):
        raise RuntimeError("TVM profiling currently supports CUDA devices only.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    return torch.device(device)


def _resolve_tvm_device(torch_device: torch.device) -> tvm.runtime.Device:
    if torch_device.type != "cuda":
        raise RuntimeError("Only CUDA devices are supported for TVM profiling.")
    index = 0 if torch_device.index is None else torch_device.index
    return tvm.cuda(index)


def compiled_artifact_paths(
    network_name: str,
    batch_size: int,
    input_size: int,
    precision_tag: str = "fp32",
    output_dir: Optional[pathlib.Path] = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
    target_dir = pathlib.Path(output_dir) if output_dir else DEFAULT_COMPILED_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{network_name}_bs{batch_size}_sz{input_size}_{precision_tag}"
    return target_dir / f"{stem}.so", target_dir / f"{stem}_params.npz"


def standard_tvm_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--input_size", type=int, default=224, help="Square input resolution (H=W)")
    parser.add_argument("--num_runs", type=int, default=100)
    parser.add_argument("--warm_up", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--compiled_lib_path", type=str, default=None)
    parser.add_argument("--compiled_params_path", type=str, default=None)
    return parser


def _load_params(params_path: pathlib.Path, device: tvm.runtime.Device) -> list:
    npz = np.load(params_path)
    ordered_keys = sorted(npz.files, key=lambda key: int(key.split("_")[1]) if "_" in key else key)
    return [tvm.runtime.tensor(npz[key], device=device) for key in ordered_keys]


def profile_tvm_network(
    compiled_lib_path: str,
    compiled_params_path: str,
    input_shape: InputShape,
    batch_size: int = 1,
    num_runs: int = 100,
    warm_up: int = 10,
    device: str = "cuda",
    dtype: np.dtype = np.float32,
    range_prefix: str = "network_tvm",
) -> None:
    torch_device = _ensure_cuda(device)
    tvm_device = _resolve_tvm_device(torch_device)

    lib_path = pathlib.Path(compiled_lib_path)
    params_path = pathlib.Path(compiled_params_path)
    if not lib_path.exists():
        raise SystemExit(f"TVM compiled library not found: {lib_path}")
    if not params_path.exists():
        raise SystemExit(f"TVM parameter file not found: {params_path}")

    lib = tvm_load_module(str(lib_path))
    vm = relax.VirtualMachine(lib, tvm_device)
    params = _load_params(params_path, tvm_device)

    sample = np.random.randn(batch_size, input_shape[0], input_shape[1], input_shape[2]).astype(dtype)
    input_tensor = tvm.runtime.tensor(sample, device=tvm_device)

    for _ in range(max(0, warm_up)):
        _ = vm["main"](input_tensor, *params)
    torch.cuda.synchronize(torch_device)

    for idx in range(max(0, num_runs)):
        marker = f"{range_prefix}_run_{idx}"
        torch.cuda.nvtx.range_push(marker)
        _ = vm["main"](input_tensor, *params)
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize(torch_device)
