from pathlib import Path
import sys

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from network.tensorrt.base_profiler import (
    compiled_artifact_path,
    profile_trt_network,
    standard_trt_arg_parser,
)

NETWORK_NAME = "shufflenet"


def _default_compiled_model(batch_size: int, input_size: int) -> Path:
    return compiled_artifact_path(NETWORK_NAME, batch_size, input_size)


def main() -> None:
    parser = standard_trt_arg_parser("TensorRT ShuffleNetV2 profiling")
    args = parser.parse_args()

    compiled_path = Path(args.compiled_model_path) if args.compiled_model_path else _default_compiled_model(
        args.batch_size,
        args.input_size,
    )
    if not compiled_path.exists():
        raise SystemExit(
            f"Compiled TensorRT model not found at {compiled_path}. "
            "Run src/network/tensorrt/compile_all_tensorrt.py first."
        )

    profile_trt_network(
        compiled_model_path=str(compiled_path),
        input_shape=(3, args.input_size, args.input_size),
        batch_size=args.batch_size,
        num_runs=args.num_runs,
        warm_up=args.warm_up,
        device=args.device,
        range_prefix="shufflenet_trt",
    )


if __name__ == "__main__":
    main()
