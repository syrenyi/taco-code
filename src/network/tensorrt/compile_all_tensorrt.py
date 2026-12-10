import argparse
import pathlib
import sys
from typing import Callable, Dict, Optional

SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch
import torch_tensorrt
from torchvision import models

from network.tensorrt.base_profiler import compiled_artifact_path, DEFAULT_COMPILED_DIR


def _build_mobilenet():
    return models.mobilenet_v2(weights=None)


def _build_resnet18():
    return models.resnet18(weights=None)


def _build_resnet34():
    return models.resnet34(weights=None)


def _build_resnet50():
    return models.resnet50(weights=None)


def _build_squeezenet():
    return models.squeezenet1_1(weights=None)


def _build_vgg11():
    return models.vgg11(weights=None)


def _build_vgg16():
    return models.vgg16(weights=None)


def _build_vgg19():
    return models.vgg19(weights=None)


def _build_alexnet():
    return models.alexnet(weights=None)


def _build_googlenet():
    return models.googlenet(weights=None, aux_logits=False, transform_input=False)


def _build_shufflenet():
    return models.shufflenet_v2_x1_0(weights=None)


NETWORK_BUILDERS: Dict[str, Callable[[], torch.nn.Module]] = {
    "mobilenet": _build_mobilenet,
    "resnet18": _build_resnet18,
    "resnet34": _build_resnet34,
    "resnet50": _build_resnet50,
    "squeezenet": _build_squeezenet,
    "vgg11": _build_vgg11,
    "vgg16": _build_vgg16,
    "vgg19": _build_vgg19,
    "alexnet": _build_alexnet,
    "googlenet": _build_googlenet,
    "shufflenet": _build_shufflenet,
}


def compile_network(
    name: str,
    build_fn: Callable[[], torch.nn.Module],
    batch_size: int,
    input_size: int,
    optimization_level: int,
    workspace_size: int,
    force: bool,
    output_dir: pathlib.Path,
) -> Optional[pathlib.Path]:
    artifact_path = compiled_artifact_path(name, batch_size, input_size, precision_tag="fp16", output_dir=output_dir)
    if artifact_path.exists() and not force:
        print(f"[Skip] {name}: artifact already exists at {artifact_path}")
        return artifact_path

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for TensorRT compilation.")

    device = torch.device("cuda")
    dtype = torch.float16
    model = build_fn().to(device=device).eval().to(dtype)
    example = torch.randn(batch_size, 3, input_size, input_size, device=device, dtype=dtype)

    print(f"[Compile] {name}: batch={batch_size}, input={input_size}x{input_size}, opt={optimization_level}")
    # with torch_tensorrt.logging.graphs():
    trt_module = torch_tensorrt.compile(
        model,
        inputs=[example],
        enabled_precisions={dtype},
        workspace_size=workspace_size,
        min_block_size=1,
        optimization_level=optimization_level,
    )

    scripted = torch.jit.trace(trt_module, [example])
    torch.jit.save(scripted, str(artifact_path))
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    print(f"[OK] Saved TensorRT module to {artifact_path}")
    return artifact_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile all selected networks to TensorRT TorchScript modules")
    parser.add_argument("--networks", type=str, default="all", help="Comma-separated list or 'all'")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--optimization_level", type=int, default=3)
    parser.add_argument("--workspace_size_mb", type=int, default=256, help="Builder workspace size in MB")
    parser.add_argument("--force", action="store_true", help="Overwrite existing artifacts")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_COMPILED_DIR),
        help="Directory to store compiled TensorRT artifacts",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested = set(NETWORK_BUILDERS.keys()) if args.networks == "all" else {item.strip() for item in args.networks.split(",") if item.strip()}

    missing = requested - NETWORK_BUILDERS.keys()
    if missing:
        raise SystemExit(f"Unknown network names: {', '.join(sorted(missing))}")

    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace_size = args.workspace_size_mb << 20

    for name in sorted(requested):
        build_fn = NETWORK_BUILDERS[name]
        compile_network(
            name=name,
            build_fn=build_fn,
            batch_size=args.batch_size,
            input_size=args.input_size,
            optimization_level=args.optimization_level,
            workspace_size=workspace_size,
            force=args.force,
            output_dir=output_dir,
        )

    print("All requested networks processed.")


if __name__ == "__main__":
    main()
