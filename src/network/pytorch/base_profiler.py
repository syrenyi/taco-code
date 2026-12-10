import argparse
import torch
from typing import Callable, Tuple

InputShape = Tuple[int, int, int]


def ensure_cuda(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    return torch.device(device)


def profile_network(
    build_model_fn: Callable[[], torch.nn.Module],
    input_shape: InputShape,
    batch_size: int = 1,
    num_runs: int = 100,
    warm_up: int = 10,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    range_prefix: str = "network",
) -> None:
    torch_device = ensure_cuda(device)
    torch.backends.cudnn.benchmark = True

    model = build_model_fn().to(device=torch_device, dtype=dtype).eval()
    example = torch.randn(batch_size, input_shape[0], input_shape[1], input_shape[2], device=torch_device, dtype=dtype)

    with torch.no_grad():
        for _ in range(warm_up):
            _ = model(example)
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)

        for idx in range(num_runs):
            marker = f"{range_prefix}_run_{idx}"
            torch.cuda.nvtx.range_push(marker)
            _ = model(example)
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(torch_device)


def standard_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--input_size", type=int, default=224, help="Square input resolution (H=W)")
    parser.add_argument("--num_runs", type=int, default=100)
    parser.add_argument("--warm_up", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    return parser