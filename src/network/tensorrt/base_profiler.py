import argparse
import pathlib
from typing import Optional, Tuple

import torch
import torch_tensorrt  # noqa: F401 - required to register TRT custom ops

InputShape = Tuple[int, int, int]
DEFAULT_COMPILED_DIR = pathlib.Path(__file__).resolve().parent / "compiled"


def ensure_cuda(device: str) -> torch.device:
    if not device.startswith("cuda"):
        raise RuntimeError("TensorRT profiling only supports CUDA devices.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    return torch.device(device)


def compiled_artifact_path(
    network_name: str,
    batch_size: int,
    input_size: int,
    precision_tag: str = "fp16",
    output_dir: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    target_dir = pathlib.Path(output_dir) if output_dir else DEFAULT_COMPILED_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{network_name}_bs{batch_size}_sz{input_size}_{precision_tag}.pt"
    return target_dir / filename


def standard_trt_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--input_size", type=int, default=224, help="Square input resolution (H=W)")
    parser.add_argument("--num_runs", type=int, default=100)
    parser.add_argument("--warm_up", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--compiled_model_path", type=str, default=None)
    return parser


def profile_trt_network(
    compiled_model_path: str,
    input_shape: InputShape,
    batch_size: int = 1,
    num_runs: int = 100,
    warm_up: int = 10,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    range_prefix: str = "network_trt",
) -> None:
    torch_device = ensure_cuda(device)

    artifact = pathlib.Path(compiled_model_path)
    if not artifact.exists():
        raise SystemExit(f"Compiled TensorRT artifact not found: {artifact}")

    if dtype not in (torch.float16, torch.float32):
        raise ValueError("TensorRT profiling currently supports fp16 or fp32 inputs only.")

    torch.backends.cudnn.benchmark = True
    model = torch.jit.load(str(artifact), map_location=torch_device).eval().to(device=torch_device)
    if dtype == torch.float16:
        model = model.half()
    else:
        model = model.float()

    example = torch.randn(
        batch_size,
        input_shape[0],
        input_shape[1],
        input_shape[2],
        device=torch_device,
        dtype=dtype,
    )

    with torch.no_grad():
        for _ in range(max(0, warm_up)):
            _ = model(example)
        torch.cuda.synchronize(torch_device)

        for idx in range(max(0, num_runs)):
            marker = f"{range_prefix}_run_{idx}"
            torch.cuda.nvtx.range_push(marker)
            _ = model(example)
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(torch_device)
