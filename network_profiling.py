import argparse
import csv
import importlib.util
import os
import pathlib
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from types import ModuleType
from typing import Callable, List, Optional, Tuple


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if SRC_ROOT.exists():
    src_str = str(SRC_ROOT)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

DEFAULT_LATENCY_OUTPUT = PROJECT_ROOT / "network_latency.csv"
LATENCY_DEFAULT_RUNS = 100
LATENCY_DEFAULT_WARM_UP = 10
SUPPORTED_BACKENDS = ["pytorch", "tensorrt", "tvm"]
TASK_PROFILE = "profile"
TASK_LATENCY = "latency"

# Python 解释器：默认取当前解释器，可用环境变量 PYTHON 覆盖
# （实验环境为 conda env dnnmc3：conda activate dnnmc3）
PYTHON_EXECUTABLE = os.environ.get("PYTHON", sys.executable)
NSYS_EXECUTABLE = "/usr/local/bin/nsys"
NETWORK_REPORTS_DIR = "net-reports"
TENSORRT_COMPILED_DIR = pathlib.Path("src/network/tensorrt/compiled")
TVM_COMPILED_DIR = pathlib.Path("src/network/tvm/compiled")
NETWORK_BACKENDS = ["pytorch", "tensorrt", "tvm"]
TVM_AVAILABLE_PASSES = [
]

NETWORK_SPECS = [
    {
        "name": "mobilenet",
        "display_name": "MobileNetV2",
        "scripts": {
            "pytorch": "src/network/pytorch/mobilenet_pytorch.py",
            "tensorrt": "src/network/tensorrt/mobilenet_tensorrt.py",
            "tvm": "src/network/tvm/mobilenet_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "resnet18",
        "display_name": "ResNet-18",
        "scripts": {
            "pytorch": "src/network/pytorch/resnet18_pytorch.py",
            "tensorrt": "src/network/tensorrt/resnet18_tensorrt.py",
            "tvm": "src/network/tvm/resnet18_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "resnet34",
        "display_name": "ResNet-34",
        "scripts": {
            "pytorch": "src/network/pytorch/resnet34_pytorch.py",
            "tensorrt": "src/network/tensorrt/resnet34_tensorrt.py",
            "tvm": "src/network/tvm/resnet34_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "resnet50",
        "display_name": "ResNet-50",
        "scripts": {
            "pytorch": "src/network/pytorch/resnet50_pytorch.py",
            "tensorrt": "src/network/tensorrt/resnet50_tensorrt.py",
            "tvm": "src/network/tvm/resnet50_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "squeezenet",
        "display_name": "SqueezeNet",
        "scripts": {
            "pytorch": "src/network/pytorch/squeezenet_pytorch.py",
            "tensorrt": "src/network/tensorrt/squeezenet_tensorrt.py",
            "tvm": "src/network/tvm/squeezenet_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "vgg11",
        "display_name": "VGG-11",
        "scripts": {
            "pytorch": "src/network/pytorch/vgg11_pytorch.py",
            "tensorrt": "src/network/tensorrt/vgg11_tensorrt.py",
            "tvm": "src/network/tvm/vgg11_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "vgg16",
        "display_name": "VGG-16",
        "scripts": {
            "pytorch": "src/network/pytorch/vgg16_pytorch.py",
            "tensorrt": "src/network/tensorrt/vgg16_tensorrt.py",
            "tvm": "src/network/tvm/vgg16_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "vgg19",
        "display_name": "VGG-19",
        "scripts": {
            "pytorch": "src/network/pytorch/vgg19_pytorch.py",
            "tensorrt": "src/network/tensorrt/vgg19_tensorrt.py",
            "tvm": "src/network/tvm/vgg19_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "alexnet",
        "display_name": "AlexNet",
        "scripts": {
            "pytorch": "src/network/pytorch/alexnet_pytorch.py",
            "tensorrt": "src/network/tensorrt/alexnet_tensorrt.py",
            "tvm": "src/network/tvm/alexnet_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "googlenet",
        "display_name": "GoogleNet",
        "scripts": {
            "pytorch": "src/network/pytorch/googlenet_pytorch.py",
            "tensorrt": "src/network/tensorrt/googlenet_tensorrt.py",
            "tvm": "src/network/tvm/googlenet_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
    {
        "name": "shufflenet",
        "display_name": "ShuffleNetV2",
        "scripts": {
            "pytorch": "src/network/pytorch/shufflenet_pytorch.py",
            "tensorrt": "src/network/tensorrt/shufflenet_tensorrt.py",
            "tvm": "src/network/tvm/shufflenet_tvm.py",
        },
        "batch_size": 1,
        "input_size": 224,
    },
]


@dataclass
class LatencyResult:
    backend: str
    network: str
    display_name: str
    batch_size: int
    input_size: int
    num_runs: int
    average_latency_ms: float


def _resolve_pythonpath() -> str:
    seen = set()
    entries = []

    def add(path: str) -> None:
        norm = path.strip()
        if not norm or norm in seen:
            return
        entries.append(norm)
        seen.add(norm)

    base = os.environ.get("PYTHONPATH", "")
    for item in base.split(os.pathsep):
        add(item)

    tvm_home = os.environ.get("TVM_HOME")
    if tvm_home:
        add(str(pathlib.Path(tvm_home) / "python"))
        add(str(pathlib.Path(tvm_home) / "ffi/python"))

    fallback_tvm = pathlib.Path(__file__).resolve().parents[1] / "tvm"
    if fallback_tvm.exists():
        add(str(fallback_tvm / "python"))
        add(str(fallback_tvm / "ffi/python"))

    project_root = pathlib.Path(__file__).resolve().parent
    add(str(project_root))
    src_root = project_root / "src"
    if src_root.exists():
        add(str(src_root))

    if not entries:
        try:
            tvm_root = subprocess.check_output(
                [
                    PYTHON_EXECUTABLE,
                    "-c",
                    "import pathlib, tvm; print(pathlib.Path(tvm.__file__).resolve().parents[1])",
                ],
                text=True,
                env=os.environ,
            ).strip()
            add(tvm_root)
        except subprocess.SubprocessError:
            pass

    return os.pathsep.join(entries)


def check_privileges() -> None:
    if os.geteuid() != 0:
        raise SystemExit("请使用 sudo 运行 network_profiling.py，以启用 jetson_clocks 和 nsys")


def _resolve_tensorrt_artifact(spec: dict) -> pathlib.Path:
    batch = spec.get("batch_size", 1)
    input_res = spec.get("input_size", 224)
    return TENSORRT_COMPILED_DIR / f"{spec['name']}_bs{batch}_sz{input_res}_fp16.pt"


def _resolve_tvm_artifacts(
    spec: dict,
    pass_name: Optional[str] = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
    batch = spec.get("batch_size", 1)
    input_res = spec.get("input_size", 224)
    stem = f"{spec['name']}_bs{batch}_sz{input_res}_fp32"
    artifact_root = TVM_COMPILED_DIR / pass_name if pass_name else TVM_COMPILED_DIR
    return (
        artifact_root / f"{stem}.so",
        artifact_root / f"{stem}_params.npz",
    )


def _prepare_command(
    script_path: str,
    spec: dict,
    pythonpath_value: str,
    report_filename: str,
    backend: str,
    tvm_pass_name: Optional[str] = None,
) -> list:
    pythonpath_arg = f"PYTHONPATH={pythonpath_value}" if pythonpath_value else "PYTHONPATH="
    cmd = [
        "sudo",
        "-E",
        NSYS_EXECUTABLE,
        "profile",
        "--trace=nvtx,cuda",
        "--soc-metrics=true",
        "--soc-metrics-set=file:dram.config",
        "--soc-metrics-frequency=100000",
        "-o",
        report_filename,
        "-f",
        "true",
        "/usr/bin/env",
        pythonpath_arg,
        PYTHON_EXECUTABLE,
        script_path,
        "--batch_size",
        str(spec.get("batch_size", 1)),
        "--input_size",
        str(spec.get("input_size", 224)),
        "--num_runs",
        "100",
        "--warm_up",
        "10",
        "--device",
        "cuda",
    ]
    if backend == "tensorrt":
        compiled_artifact = _resolve_tensorrt_artifact(spec)
        cmd.extend(["--compiled_model_path", str(compiled_artifact)])
    elif backend == "tvm":
        lib_path, params_path = _resolve_tvm_artifacts(spec, pass_name=tvm_pass_name)
        cmd.extend([
            "--compiled_lib_path",
            str(lib_path),
            "--compiled_params_path",
            str(params_path),
        ])
    return cmd


def _module_from_script(script_rel_path: str) -> Optional[ModuleType]:
    script_path = (PROJECT_ROOT / script_rel_path).resolve()
    if not script_path.exists():
        return None

    module_token = f"latency_{script_path.stem}_{abs(hash(script_path))}"
    spec = importlib.util.spec_from_file_location(module_token, script_path)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _benchmark_callable(
    run_once: Callable[[], None],
    num_runs: int,
    warm_up: int,
    sync_hooks: Optional[List[Callable[[], None]]] = None,
) -> List[float]:
    total_runs = max(0, num_runs)
    sync_hooks = sync_hooks or []

    for _ in range(max(0, warm_up)):
        run_once()

    for hook in sync_hooks:
        hook()

    measurements: List[float] = []
    if total_runs == 0:
        return measurements

    for _ in range(total_runs):
        for hook in sync_hooks:
            hook()
        start = time.perf_counter()
        run_once()
        for hook in sync_hooks:
            hook()
        end = time.perf_counter()
        measurements.append((end - start) * 1000.0)

    return measurements


def _resolve_torch_device(device: str, require_cuda: bool = False):
    import torch

    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    elif require_cuda:
        raise RuntimeError("This backend requires a CUDA-capable device.")

    return torch_device


def _measure_pytorch_latency(spec: dict, num_runs: int, warm_up: int, device: str) -> Optional[float]:
    script_rel = spec["scripts"].get("pytorch")
    if not script_rel:
        return None

    module = _module_from_script(script_rel)
    if module is None:
        print(f"[Skip] Unable to import PyTorch module for {spec['display_name']}.")
        return None

    build_fn = getattr(module, "build_model", None)
    if not callable(build_fn):
        print(f"[Skip] Module {script_rel} does not expose build_model().")
        return None

    import torch

    torch_device = _resolve_torch_device(device)
    torch.backends.cudnn.benchmark = True

    batch = spec.get("batch_size", 1)
    input_size = spec.get("input_size", 224)
    example = torch.randn(batch, 3, input_size, input_size, device=torch_device, dtype=torch.float32)

    model = build_fn().to(device=torch_device, dtype=example.dtype).eval()

    sync_hooks: List[Callable[[], None]] = []
    if torch_device.type == "cuda":
        sync_hooks.append(lambda dev=torch_device: torch.cuda.synchronize(dev))

    with torch.inference_mode():
        durations = _benchmark_callable(lambda: model(example), num_runs, warm_up, sync_hooks)

    if not durations:
        return None

    return sum(durations) / len(durations)


def _measure_tensorrt_latency(spec: dict, num_runs: int, warm_up: int, device: str) -> Optional[float]:
    artifact = _resolve_tensorrt_artifact(spec)
    if not artifact.exists():
        print(
            "[Skip] Compiled TensorRT artifact not found for "
            f"{spec['display_name']}: {artifact}"
        )
        return None

    import torch

    torch_device = _resolve_torch_device(device, require_cuda=True)
    torch.backends.cudnn.benchmark = True

    model = torch.jit.load(str(artifact), map_location=torch_device).eval()
    model = model.half()

    batch = spec.get("batch_size", 1)
    input_size = spec.get("input_size", 224)
    example = torch.randn(
        batch,
        3,
        input_size,
        input_size,
        device=torch_device,
        dtype=torch.float16,
    )

    sync_hooks = [lambda dev=torch_device: torch.cuda.synchronize(dev)]

    with torch.inference_mode():
        durations = _benchmark_callable(lambda: model(example), num_runs, warm_up, sync_hooks)

    if not durations:
        return None

    return sum(durations) / len(durations)


def _load_tvm_params(params_path: pathlib.Path, device) -> List:
    import numpy as np
    import tvm

    npz = np.load(params_path)
    ordered_keys = sorted(
        npz.files,
        key=lambda key: int(key.split("_")[1]) if "_" in key else key,
    )
    return [tvm.runtime.tensor(npz[key], device=device) for key in ordered_keys]


def _resolve_tvm_device(torch_device) -> "tvm.runtime.Device":
    import tvm

    if getattr(torch_device, "type", None) != "cuda":
        raise RuntimeError("TVM latency measurement currently supports CUDA devices only.")
    index = 0 if torch_device.index is None else torch_device.index
    return tvm.cuda(index)


def _measure_tvm_latency(
    spec: dict,
    num_runs: int,
    warm_up: int,
    device: str,
    pass_name: Optional[str] = None,
) -> Optional[float]:
    lib_path, params_path = _resolve_tvm_artifacts(spec, pass_name=pass_name)
    if not lib_path.exists() or not params_path.exists():
        print(
            "[Skip] Compiled TVM artifacts not found for "
            f"{spec['display_name']}: lib={lib_path}, params={params_path}"
        )
        return None

    import numpy as np
    import torch
    import tvm
    from tvm import relax
    from tvm.runtime import load_module as tvm_load_module

    torch_device = _resolve_torch_device(device, require_cuda=True)
    tvm_device = _resolve_tvm_device(torch_device)

    lib = tvm_load_module(str(lib_path))
    vm = relax.VirtualMachine(lib, tvm_device)
    params = _load_tvm_params(params_path, tvm_device)

    batch = spec.get("batch_size", 1)
    input_size = spec.get("input_size", 224)
    sample = np.random.randn(batch, 3, input_size, input_size).astype(np.float32)
    input_tensor = tvm.runtime.tensor(sample, device=tvm_device)

    def _sync_torch(dev=torch_device):
        torch.cuda.synchronize(dev)

    def _sync_tvm(device=tvm_device):
        device.sync()

    sync_hooks = [_sync_torch, _sync_tvm]

    def _run():
        vm["main"](input_tensor, *params)

    durations = _benchmark_callable(_run, num_runs, warm_up, sync_hooks)

    if not durations:
        return None

    return sum(durations) / len(durations)


def _measure_latency_for_backend(
    backend: str,
    spec: dict,
    num_runs: int,
    warm_up: int,
    device: str,
    tvm_pass_name: Optional[str] = None,
) -> Optional[float]:
    if backend == "pytorch":
        return _measure_pytorch_latency(spec, num_runs, warm_up, device)
    if backend == "tensorrt":
        return _measure_tensorrt_latency(spec, num_runs, warm_up, device)
    if backend == "tvm":
        return _measure_tvm_latency(spec, num_runs, warm_up, device, pass_name=tvm_pass_name)

    print(f"[Skip] Unsupported backend '{backend}' for latency measurement.")
    return None


def _write_latency_csv(output_path: pathlib.Path, results: List[LatencyResult]) -> float:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overall = sum(item.average_latency_ms for item in results) / len(results)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "backend",
            "network",
            "display_name",
            "batch_size",
            "input_size",
            "num_runs",
            "average_latency_ms",
        ])
        for item in results:
            writer.writerow([
                item.backend,
                item.network,
                item.display_name,
                item.batch_size,
                item.input_size,
                item.num_runs,
                f"{item.average_latency_ms:.4f}",
            ])
        writer.writerow([
            "ALL",
            "ALL",
            "",
            "",
            "",
            "",
            f"{overall:.4f}",
        ])

    return overall


def run_latency_benchmark(
    selected_backends: Optional[List[str]] = None,
    output_csv: pathlib.Path = DEFAULT_LATENCY_OUTPUT,
    num_runs: int = LATENCY_DEFAULT_RUNS,
    warm_up: int = LATENCY_DEFAULT_WARM_UP,
    device: str = "cuda",
    tvm_pass_name: Optional[str] = None,
) -> None:
    backends = list(selected_backends) if selected_backends else NETWORK_BACKENDS
    backends = backends or NETWORK_BACKENDS

    results: List[LatencyResult] = []

    print("\n" + "#" * 80)
    print("## NETWORK LATENCY BENCHMARK ##")
    print("#" * 80)
    print(f"Target device: {device}")
    print(f"Runs per network: {num_runs}, Warm-up: {warm_up}")

    for backend in backends:
        print("\n" + "=" * 60)
        print(f"Backend: {backend}")
        print("=" * 60)

        for spec in NETWORK_SPECS:
            display_name = spec["display_name"]
            print(f"Measuring {display_name} ...", end=" ")
            try:
                avg_latency = _measure_latency_for_backend(
                    backend,
                    spec,
                    num_runs,
                    warm_up,
                    device,
                    tvm_pass_name=tvm_pass_name,
                )
            except Exception as exc:  # pylint: disable=broad-except
                print(f"[Error] {exc}")
                continue

            if avg_latency is None:
                print("skipped.")
                continue

            print(f"{avg_latency:.4f} ms")
            results.append(
                LatencyResult(
                    backend=backend,
                    network=spec["name"],
                    display_name=display_name,
                    batch_size=spec.get("batch_size", 1),
                    input_size=spec.get("input_size", 224),
                    num_runs=num_runs,
                    average_latency_ms=avg_latency,
                )
            )

    if not results:
        print("\n[Warning] No latency measurements were recorded.")
        return

    overall_avg = _write_latency_csv(output_csv, results)
    print("\nLatency benchmark complete.")
    print(f"Results saved to: {output_csv}")
    print(f"Overall average latency: {overall_avg:.4f} ms")


def run_all_network_tests(
    selected_backends: Optional[List[str]] = None,
    tvm_pass_name: Optional[str] = None,
    tvm_round_interval: float = 0.0,
) -> None:
    check_privileges()

    reports_root = pathlib.Path(NETWORK_REPORTS_DIR)
    reports_root.mkdir(exist_ok=True)

    pythonpath_value = _resolve_pythonpath()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backends = list(selected_backends) if selected_backends else NETWORK_BACKENDS
    backends = backends or NETWORK_BACKENDS

    for backend in backends:
        backend_root = reports_root / backend
        backend_root.mkdir(parents=True, exist_ok=True)
        print("\n" + "#" * 80)
        print(f"## NETWORK BACKEND: {backend.upper()} ##")
        print("#" * 80)

        if backend == "tvm":
            if tvm_pass_name:
                passes_to_run = [tvm_pass_name]
            else:
                passes_to_run = list(TVM_AVAILABLE_PASSES)
        else:
            passes_to_run = [None]

        for pass_index, current_pass in enumerate(passes_to_run):
            current_backend_dir = (
                backend_root if current_pass is None else backend_root / current_pass
            )
            current_backend_dir.mkdir(parents=True, exist_ok=True)

            if backend == "tvm":
                pass_dir = TVM_COMPILED_DIR / current_pass
                if not pass_dir.exists():
                    print(f"[Skip] TVM artifacts directory missing for pass '{current_pass}': {pass_dir}")
                    continue
                print(f"\n>>> Running TVM pass: {current_pass}")
            else:
                pass_dir = None

            for spec in NETWORK_SPECS:
                display_name = spec["display_name"]
                print("\n" + "=" * 60)
                print(f"NETWORK: {display_name}")
                print("=" * 60)

                script_path = spec["scripts"].get(backend)
                if not script_path:
                    print(f"[Skip] No script registered for {display_name} on backend {backend}.")
                    continue

                if not os.path.exists(script_path):
                    print(f"[Skip] Script not found: {script_path}")
                    continue

                if backend == "tensorrt":
                    artifact_path = _resolve_tensorrt_artifact(spec)
                    if not artifact_path.exists():
                        print(f"[Skip] Compiled TensorRT artifact not found: {artifact_path}")
                        continue
                elif backend == "tvm":
                    lib_path, params_path = _resolve_tvm_artifacts(spec, pass_name=current_pass)
                    if not lib_path.exists() or not params_path.exists():
                        print(
                            "[Skip] Compiled TVM artifacts not found: "
                            f"lib={lib_path}, params={params_path}"
                        )
                        continue

                report_filename = str(current_backend_dir / f"{backend}_{spec['name']}_nsys.nsys-rep")
                cmd = _prepare_command(
                    script_path,
                    spec,
                    pythonpath_value,
                    report_filename,
                    backend,
                    tvm_pass_name=current_pass,
                )

                print(f"Executing: {' '.join(cmd)}")
                try:
                    subprocess.run(cmd, check=True)
                    print(f"Report saved to {report_filename}")
                except subprocess.CalledProcessError as exc:
                    print(f"[Error] Profiling {display_name} failed with return code {exc.returncode}")

            if (
                backend == "tvm"
                and tvm_round_interval > 0
                and pass_index < len(passes_to_run) - 1
            ):
                print(f"等待 {tvm_round_interval} 秒后继续下一轮TVM实验...")
                time.sleep(tvm_round_interval)

    print("\nAll network profiling finished!")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Network profiling and latency utilities")
    parser.add_argument(
        "--task",
        choices=[TASK_PROFILE, TASK_LATENCY],
        default=TASK_PROFILE,
        help="Select 'profile' for nsys profiling or 'latency' for averaged inference timing.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=SUPPORTED_BACKENDS,
        default=list(NETWORK_BACKENDS),
        help="Backends to process.",
    )
    parser.add_argument(
        "--pass-name",
        dest="pass_name",
        type=str,
        default="",
        help="当后端为 TVM 时，指定 src/network/tvm/compiled 下的子目录；留空则依次跑完全部预定义 pass。",
    )
    parser.add_argument(
        "--tvm-round-interval",
        type=float,
        default=60.0,
        help="TVM 后端连续实验之间的等待秒数。",
    )
    parser.add_argument(
        "--latency-output",
        type=str,
        default=str(DEFAULT_LATENCY_OUTPUT),
        help="CSV path for latency benchmark results.",
    )
    parser.add_argument(
        "--latency-device",
        type=str,
        default="cuda",
        help="Device identifier used for latency benchmarking (e.g., cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--latency-runs",
        type=int,
        default=LATENCY_DEFAULT_RUNS,
        help="Number of measured inference runs per network.",
    )
    parser.add_argument(
        "--latency-warm-up",
        type=int,
        default=LATENCY_DEFAULT_WARM_UP,
        help="Warm-up iterations executed before measurements begin.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.task == TASK_PROFILE:
        run_all_network_tests(
            args.backends,
            tvm_pass_name=args.pass_name or None,
            tvm_round_interval=args.tvm_round_interval,
        )
        return

    output_csv = pathlib.Path(args.latency_output)
    run_latency_benchmark(
        selected_backends=args.backends,
        output_csv=output_csv,
        num_runs=args.latency_runs,
        warm_up=args.latency_warm_up,
        device=args.latency_device,
        tvm_pass_name=args.pass_name or None,
    )


if __name__ == "__main__":
    main()
