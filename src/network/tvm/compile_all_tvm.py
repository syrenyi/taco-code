import argparse
import pathlib
import sys
from typing import Callable, Dict

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import tvm
import tvm.dlight as dl
from torch.export import export
from torchvision import models
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

from network.tvm.base_profiler import DEFAULT_COMPILED_DIR, compiled_artifact_paths

DEFAULT_TARGET = tvm.target.Target("nvidia/jetson-orin-nano")
DTYPE = torch.float32

# dLight 调度标签 -> 调度类（Fallback 恒启用）。
# 单标签 pass 启用 {该调度, Fallback}；tvm_all = 全部；tvm_none = 仅 Fallback。
DLIGHT_MAP = {
    "matmul": dl.gpu.Matmul,
    "gemv": dl.gpu.GEMV,
    "reduction": dl.gpu.Reduction,
    "generalreduction": dl.gpu.GeneralReduction,
    "lowbatchgemv": dl.gpu.LowBatchGEMV,
    "transpose": dl.gpu.Transpose,
    "rmsnorm": dl.gpu.RMSNorm,
}
DEFAULT_PASS = "tvm_rmsnorm"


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


class PrintIRInstrument(tvm.ir.instrument.PassInstrument):
    def __init__(self) -> None:
        super().__init__()

    def run_before_pass(self, mod, pass_info):
        pass

    def run_after_pass(self, mod, pass_info):
        pass


def schedules_for_pass(pass_name: str):
    """pass 标签 -> dLight 调度子集（与 network_profiling.py 的 pass 目录名对应）。"""
    suffix = pass_name.removeprefix("tvm_")
    if suffix == "all":
        return [cls() for cls in DLIGHT_MAP.values()] + [dl.gpu.Fallback()]
    if suffix == "none":
        return [dl.gpu.Fallback()]
    if suffix not in DLIGHT_MAP:
        raise SystemExit(
            f"未知 pass: {pass_name}（可选: tvm_all / tvm_none / "
            f"{'/'.join('tvm_' + k for k in DLIGHT_MAP)}）")
    return [DLIGHT_MAP[suffix](), dl.gpu.Fallback()]


def _apply_schedules(mod: tvm.IRModule, schedules) -> tvm.IRModule:
    with DEFAULT_TARGET:
        seq = tvm.ir.transform.Sequential([
            relax.get_pipeline("zero"),
            dl.ApplyDefaultSchedule(*schedules),
        ])
        return seq(mod)


def _prepare_exported_program(
    build_fn: Callable[[], torch.nn.Module],
    batch_size: int,
    input_size: int,
) -> "torch.export.ExportedProgram":
    model = build_fn().eval().to(dtype=DTYPE)
    sample = torch.randn(batch_size, 3, input_size, input_size, device=torch.device("cpu"), dtype=DTYPE)
    with torch.no_grad():
        exported = export(model, (sample,))
    return exported


def compile_network(
    name: str,
    build_fn: Callable[[], torch.nn.Module],
    batch_size: int,
    input_size: int,
    force: bool,
    output_dir: pathlib.Path,
    schedules,
) -> None:
    lib_path, params_path = compiled_artifact_paths(name, batch_size, input_size, output_dir=output_dir)
    if lib_path.exists() and params_path.exists() and not force:
        print(f"[Skip] {name}: artifacts already exist -> {lib_path}")
        return

    exported = _prepare_exported_program(build_fn, batch_size, input_size)
    mod_from_torch = from_exported_program(
        exported,
        keep_params_as_inputs=True,
        unwrap_unit_return_tuple=True,
    )
    mod, params = relax.frontend.detach_params(mod_from_torch)
    mod = _apply_schedules(mod, schedules)

    print(
        f"[Compile] {name}: batch={batch_size}, input={input_size}x{input_size}, "
        f"schedules={[type(s).__name__ for s in schedules]}\n"
        f"  lib -> {lib_path}\n  params -> {params_path}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with tvm.transform.PassContext(instruments=[PrintIRInstrument()]):
        ex = tvm.compile(mod, target=DEFAULT_TARGET)
    ex.export_library(str(lib_path), workspace_dir=str(output_dir))

    param_arrays = {}
    for idx, param in enumerate(params["main"]):
        try:
            param_arrays[f"p_{idx}"] = param.numpy()
        except Exception:
            param_arrays[f"p_{idx}"] = tvm.nd.array(param, device=tvm.cpu()).numpy()
    np.savez(str(params_path), **param_arrays)
    torch.cuda.empty_cache()
    print(f"[OK] Saved TVM artifacts for {name}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile selected networks to TVM artifacts")
    parser.add_argument("--networks", type=str, default="all", help="Comma-separated list or 'all'")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--force", action="store_true", help="Recompile even if artifacts exist")
    parser.add_argument(
        "--pass",
        dest="pass_name",
        type=str,
        default=DEFAULT_PASS,
        help="dLight 调度子集标签（tvm_rmsnorm / tvm_matmul / ... / tvm_all / tvm_none），"
             "决定启用的调度并作为产物子目录 compiled/<pass_name>",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_COMPILED_DIR),
        help="Directory to store compiled TVM artifacts",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested = set(NETWORK_BUILDERS.keys()) if args.networks == "all" else {
        item.strip() for item in args.networks.split(",") if item.strip()
    }

    missing = requested - NETWORK_BUILDERS.keys()
    if missing:
        raise SystemExit(f"Unknown network names: {', '.join(sorted(missing))}")

    output_dir = pathlib.Path(args.output_dir)
    if args.pass_name:
        output_dir = output_dir / args.pass_name
    schedules = schedules_for_pass(args.pass_name)

    for name in sorted(requested):
        build_fn = NETWORK_BUILDERS[name]
        try:
            compile_network(
                name=name,
                build_fn=build_fn,
                batch_size=args.batch_size,
                input_size=args.input_size,
                force=args.force,
                output_dir=output_dir,
                schedules=schedules,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] Failed to compile {name}: {exc}")

    print("All requested networks processed.")


if __name__ == "__main__":
    main()
