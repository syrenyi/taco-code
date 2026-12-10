from pathlib import Path
import sys
from typing import Tuple

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from network.tvm.base_profiler import (
    compiled_artifact_paths,
    profile_tvm_network,
    standard_tvm_arg_parser,
)

NETWORK_NAME = "shufflenet"
RANGE_PREFIX = f"{NETWORK_NAME}_tvm"


def _default_artifacts(batch_size: int, input_size: int) -> Tuple[Path, Path]:
    return compiled_artifact_paths(NETWORK_NAME, batch_size, input_size)


def main() -> None:
    parser = standard_tvm_arg_parser("TVM ShuffleNetV2 profiling")
    args = parser.parse_args()

    default_lib, default_params = _default_artifacts(args.batch_size, args.input_size)
    lib_path = Path(args.compiled_lib_path) if args.compiled_lib_path else default_lib
    params_path = Path(args.compiled_params_path) if args.compiled_params_path else default_params

    if not lib_path.exists():
        raise SystemExit(
            f"Compiled TVM library not found at {lib_path}. Run src/network/tvm/compile_all_tvm.py first."
        )
    if not params_path.exists():
        raise SystemExit(
            f"Compiled TVM params not found at {params_path}. Run src/network/tvm/compile_all_tvm.py first."
        )

    profile_tvm_network(
        compiled_lib_path=str(lib_path),
        compiled_params_path=str(params_path),
        input_shape=(3, args.input_size, args.input_size),
        batch_size=args.batch_size,
        num_runs=args.num_runs,
        warm_up=args.warm_up,
        device=args.device,
        range_prefix=RANGE_PREFIX,
    )


if __name__ == "__main__":
    main()
