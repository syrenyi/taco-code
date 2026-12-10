import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch
import torch_tensorrt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kernel.pytorch.adaptiveavgpool_pytorch import create_model as create_adaptiveavgpool
from src.kernel.pytorch.batchnorm2d_pytorch import create_model as create_batchnorm2d
from src.kernel.pytorch.conv2d_pytorch import create_model as create_conv2d
from src.kernel.pytorch.layernorm_pytorch import create_model as create_layernorm
from src.kernel.pytorch.linear_pytorch import create_model as create_linear
from src.kernel.pytorch.pooling_pytorch import create_model as create_pooling
from src.kernel.pytorch.softmax_pytorch import create_model as create_softmax

PARAMS_FILE = PROJECT_ROOT / "parameters.json"
TRT_COMPILED_ROOT = Path(__file__).resolve().parent / "compiled"
DTYPE = torch.float16


def _ensure_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to build TensorRT artifacts for kernels.")
    return torch.device("cuda")


def _compile_and_save(
    op_name: str,
    model_name: str,
    model: torch.nn.Module,
    example_input: torch.Tensor,
    artifact_path: Path,
    optimization_level: int,
    workspace_size: int,
    device: torch.device,
) -> None:
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    # with torch_tensorrt.logging.debug():
    trt_module = torch_tensorrt.compile(
        model,
        inputs=[example_input],
        enabled_precisions={DTYPE},
        workspace_size=workspace_size,
        min_block_size=1,
        optimization_level=optimization_level,
        offload_module_to_cpu=True,
    )

    scripted = torch.jit.trace(trt_module, [example_input])
    torch.jit.save(scripted, str(artifact_path))
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    print(f"[OK] {op_name}:{model_name} -> {artifact_path}")


def _build_linear(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_linear(cfg["in_features"], cfg["out_features"]).to(device).half().eval()
    dummy = torch.randn(cfg["batch_size"], cfg["in_features"], device=device, dtype=DTYPE)
    return model, dummy, 1 << 28


def _build_conv2d(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_conv2d(
        cfg["in_channels"],
        cfg["out_channels"],
        cfg["kernel_size"],
        cfg["stride"],
        cfg["padding"],
        cfg.get("groups", 1),
    ).to(device).half().eval()
    dummy = torch.randn(
        cfg["batch_size"],
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        device=device,
        dtype=DTYPE,
    )
    return model, dummy, 1 << 28


def _build_pooling(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_pooling(cfg["kernel_size"], cfg["stride"], cfg["padding"]).to(device).half().eval()
    dummy = torch.randn(
        cfg["batch_size"],
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        device=device,
        dtype=DTYPE,
    )
    return model, dummy, 1 << 28


def _build_adaptiveavgpool(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_adaptiveavgpool(cfg.get("output_size", 1)).to(device).half().eval()
    dummy = torch.randn(
        cfg["batch_size"],
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        device=device,
        dtype=DTYPE,
    )
    return model, dummy, 1 << 30


def _build_batchnorm2d(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_batchnorm2d(cfg["in_channels"], cfg.get("eps", 1e-5), cfg.get("momentum", 0.1)).to(device).half().eval()
    dummy = torch.randn(
        cfg["batch_size"],
        cfg["in_channels"],
        cfg["height"],
        cfg["width"],
        device=device,
        dtype=DTYPE,
    )
    return model, dummy, 1 << 28


def _build_layernorm(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_layernorm(cfg["hidden_dim"]).to(device).half().eval()
    dummy = torch.randn(
        cfg["batch_size"],
        cfg["seq_len"],
        cfg["hidden_dim"],
        device=device,
        dtype=DTYPE,
    )
    return model, dummy, 1 << 28


def _build_softmax(cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, int]:
    model = create_softmax().to(device).half().eval()
    dummy = torch.randn(
        cfg["batch_size"],
        cfg["heads"],
        cfg["m"],
        cfg["n"],
        device=device,
        dtype=DTYPE,
    )
    return model, dummy, 1 << 31


OP_BUILDERS: Dict[str, Callable[[Dict[str, Any], torch.device], Tuple[torch.nn.Module, torch.Tensor, int]]] = {
    "linear": _build_linear,
    "conv2d": _build_conv2d,
    "pooling": _build_pooling,
    "adaptiveavgpool": _build_adaptiveavgpool,
    "batchnorm2d": _build_batchnorm2d,
    "layernorm": _build_layernorm,
    "softmax": _build_softmax,
}


def compile_generic(
    op: str,
    config: Dict[str, Any],
    force: bool,
    optimization_level: int,
    output_dir: Path,
    device: torch.device,
) -> None:
    builder = OP_BUILDERS.get(op)
    if not builder:
        print(f"[Warn] No compiler registered for op '{op}', skipping.")
        return

    model_name = config.get("name", "model")
    artifact_path = output_dir / f"{op}_{model_name}.pt"
    if artifact_path.exists() and not force:
        print(f"[Skip] {op}:{model_name} already compiled: {artifact_path}")
        return

    model, dummy_input, workspace_size = builder(config, device)
    _compile_and_save(op, model_name, model, dummy_input, artifact_path, optimization_level, workspace_size, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompile all TensorRT kernel models from parameters.json")
    parser.add_argument("--ops", type=str, default="all", help="Comma-separated list of ops to compile or 'all'")
    parser.add_argument("--force", action="store_true", help="Recompile even if artifact exists")
    parser.add_argument("--opt_level", type=int, default=3, help="TensorRT optimization level to use for all compilations")
    parser.add_argument(
        "--opt_tag",
        type=str,
        default=None,
        help="Name of the optimization bucket, used as a subdirectory under src/kernel/tensorrt/compiled.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = _ensure_cuda_device()
    torch.backends.cudnn.benchmark = True

    with open(PARAMS_FILE, "r") as f:
        params = json.load(f)

    wanted_ops = set(OP_BUILDERS.keys()) if args.ops == "all" else {x.strip() for x in args.ops.split(",") if x.strip()}
    opt_tag = args.opt_tag or f"opt{args.opt_level}"
    output_dir = (TRT_COMPILED_ROOT / opt_tag).resolve()

    for op, configs in params.items():
        if op not in wanted_ops:
            continue
        for cfg in configs:
            try:
                compile_generic(op, cfg, args.force, args.opt_level, output_dir, device)
            except Exception as exc:  # noqa: BLE001
                print(f"[Error] Failed to compile {op}:{cfg.get('name', 'model')} -> {exc}")

    print("All requested models compiled.")


if __name__ == "__main__":
    main()
