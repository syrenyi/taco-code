import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import tvm
from tvm import relax
import tvm.dlight as dl
from torch.export import export
from tvm.relax.frontend.torch import from_exported_program

from src.kernel.pytorch.adaptiveavgpool_pytorch import create_model as create_adaptiveavgpool
from src.kernel.pytorch.batchnorm2d_pytorch import create_model as create_batchnorm2d
from src.kernel.pytorch.conv2d_pytorch import create_model as create_conv2d
from src.kernel.pytorch.layernorm_pytorch import create_model as create_layernorm
from src.kernel.pytorch.linear_pytorch import create_model as create_linear
from src.kernel.pytorch.pooling_pytorch import create_model as create_pooling
from src.kernel.pytorch.softmax_pytorch import create_model as create_softmax

PARAMS_FILE = ROOT / "parameters.json"
DEFAULT_ARTIFACT_ROOT = ROOT / "src" / "kernel" / "tvm" / "compiled"
DEFAULT_TARGET = tvm.target.Target("nvidia/jetson-orin-nano")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

# Keys that should not be forwarded when building torch modules
EXCLUDE_KEYS = {"name", "warm_up", "num_runs"}

# 中间变量打印工具
class PrintIRInstrument(tvm.ir.instrument.PassInstrument):
    def __init__(self):
        super().__init__()
    
    def run_before_pass(self, mod, pass_info):
        # print(f"=== Before Pass {pass_info.name} ===")
        # mod.show()
        pass
    
    def run_after_pass(self, mod, pass_info):
        # print(f"=== After Pass {pass_info.name} ===")
        # mod.show()
        pass


def _build_torch_module(op: str, cfg: Dict[str, Any]) -> Tuple[torch.nn.Module, torch.Tensor]:
    if op == "linear":
        model = create_linear(cfg["in_features"], cfg["out_features"]).to(DEVICE).eval()
        inp = torch.randn(cfg["batch_size"], cfg["in_features"], device=DEVICE, dtype=DTYPE)
    elif op == "conv2d":
        model = create_conv2d(cfg["in_channels"], cfg["out_channels"], cfg["kernel_size"], cfg["stride"], cfg["padding"], cfg.get("groups", 1)).to(DEVICE).eval()
        inp = torch.randn(cfg["batch_size"], cfg["in_channels"], cfg["height"], cfg["width"], device=DEVICE, dtype=DTYPE)
    elif op == "pooling":
        model = create_pooling(cfg["kernel_size"], cfg["stride"], cfg["padding"]).to(DEVICE).eval()
        inp = torch.randn(cfg["batch_size"], cfg["in_channels"], cfg["height"], cfg["width"], device=DEVICE, dtype=DTYPE)
    elif op == "adaptiveavgpool":
        model = create_adaptiveavgpool(cfg.get("output_size")).to(DEVICE).eval()
        inp = torch.randn(cfg["batch_size"], cfg["in_channels"], cfg["height"], cfg["width"], device=DEVICE, dtype=DTYPE)
    elif op == "batchnorm2d":
        model = create_batchnorm2d(cfg["in_channels"], cfg.get("eps", 1e-5), cfg.get("momentum", 0.1)).eval()
        inp = torch.randn(cfg["batch_size"], cfg["in_channels"], cfg["height"], cfg["width"], device=DEVICE, dtype=torch.float32)
    elif op == "layernorm":
        model = create_layernorm(cfg["hidden_dim"]).to(DEVICE).eval()
        inp = torch.randn(cfg["batch_size"], cfg["seq_len"], cfg["hidden_dim"], device=DEVICE, dtype=DTYPE)
    elif op == "softmax":
        model = create_softmax().to(DEVICE).eval()
        inp = torch.randn(cfg["batch_size"], cfg["heads"], cfg["m"], cfg["n"], device=DEVICE, dtype=DTYPE)
    else:
        raise ValueError(f"Unsupported op type: {op}")

    return model, inp

# from .gemv import GEMV
# from .low_batch_gemv import LowBatchGEMV
# from .fallback import Fallback
# from .matmul import Matmul
# from .reduction import Reduction
# from .transpose import Transpose
# from .general_reduction import GeneralReduction
# from .rmsnorm import RMSNorm
def _apply_default_schedule(mod: tvm.IRModule) -> tvm.IRModule:
    with DEFAULT_TARGET:
        seq = tvm.ir.transform.Sequential([
            relax.get_pipeline("zero"),
            dl.ApplyDefaultSchedule(
                # dl.gpu.Matmul(),
                # dl.gpu.GEMV(),
                # dl.gpu.Reduction(),
                # dl.gpu.GeneralReduction(),
                # dl.gpu.LowBatchGEMV(),
                # dl.gpu.Transpose(),
                dl.gpu.RMSNorm(),
                dl.gpu.Fallback(),
            ),
        ])
        return seq(mod)


def compile_single(op: str, cfg: Dict[str, Any], artifact_dir: Path, force: bool = False) -> None:
    model_name = cfg.get("name", "model")
    lib_path = artifact_dir / f"{op}_{model_name}.so"
    params_path = artifact_dir / f"{op}_{model_name}_params.npz"

    if lib_path.exists() and params_path.exists() and not force:
        print(f"[Skip] {op}:{model_name} already compiled -> {lib_path}")
        return

    artifact_dir.mkdir(parents=True, exist_ok=True)

    model, sample_input = _build_torch_module(op, cfg)
    with torch.no_grad():
        exported = export(model, (sample_input,))

    mod_from_torch = from_exported_program(
        exported,
        keep_params_as_input=True,
        unwrap_unit_return_tuple=True,
    )
    mod, params = relax.frontend.detach_params(mod_from_torch)

    mod = _apply_default_schedule(mod)

    print(f"Compiling {op}:{model_name} for target {DEFAULT_TARGET.kind}\n  lib -> {lib_path}\n  params -> {params_path}")
    
    # Pass pipline调整
    with tvm.transform.PassContext(instruments=[PrintIRInstrument()]):
        ex = tvm.compile(mod, target=DEFAULT_TARGET)
    ex.export_library(str(lib_path), workspace_dir=str(artifact_dir))

    # Ensure params are moved to host for saving while preserving fp16
    param_arrays = {}
    for i, p in enumerate(params["main"]):
        try:
            param_arrays[f"p_{i}"] = p.numpy()
        except Exception:
            param_arrays[f"p_{i}"] = tvm.nd.array(p, device=tvm.cpu()).numpy()
    np.savez(str(params_path), **param_arrays)
    print(f"Saved artifacts for {op}:{model_name}\n")


def compile_all(selected_ops: Tuple[str, ...], artifact_dir: Path, force: bool = False) -> None:
    with open(PARAMS_FILE, "r") as f:
        params = json.load(f)

    for op, configs in params.items():
        if selected_ops and op not in selected_ops:
            continue
        for cfg in configs:
            try:
                compile_single(op, cfg, artifact_dir, force)
            except Exception as exc:  # noqa: BLE001
                print(f"[Error] Failed to compile {op}:{cfg.get('name', 'model')} -> {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile all operators to TVM artifacts")
    parser.add_argument("--ops", type=str, default="all", help="Comma-separated list of op types or 'all'")
    parser.add_argument("--force", action="store_true", help="Recompile even if artifacts exist")
    parser.add_argument(
        "--artifact_tag",
        type=str,
        default="default",
        help="Subdirectory name under src/kernel/tvm/compiled used to store artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ops = tuple() if args.ops == "all" else tuple(x.strip() for x in args.ops.split(",") if x.strip())
    artifact_dir = (DEFAULT_ARTIFACT_ROOT / args.artifact_tag).resolve()
    compile_all(ops, artifact_dir, args.force)


if __name__ == "__main__":
    main()
