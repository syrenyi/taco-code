import argparse
import os
import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime

# --- 全局配置 ---
# Python 解释器：默认取当前解释器，可用环境变量 PYTHON 覆盖
# （实验环境为 conda env dnnmc3：conda activate dnnmc3）
PYTHON_EXECUTABLE = os.environ.get("PYTHON", sys.executable)
NSYS_EXECUTABLE = "/usr/local/bin/nsys"

# 报告和参数文件配置
REPORTS_DIR = "reports"
PARAMS_FILE = "parameters.json"
# 编译后模型的存放目录
TRT_COMPILED_ROOT = pathlib.Path("src/kernel/tensorrt/compiled")
TVM_ARTIFACTS_ROOT = pathlib.Path("src/kernel/tvm/compiled")


TVM_PASS_ARTIFACTS = {
}

# 定义所有需要测试的后端
BACKENDS_TO_TEST = ["pytorch", "torchcompile", "tensorrt", "tvm"]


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


def _parse_cli_args():
    parser = argparse.ArgumentParser(description="Run profiling experiments across backends.")
    parser.add_argument(
        "--tvm-passes",
        default="all",
        help="Comma separated list of TVM passes to test (default: all).",
    )
    parser.add_argument(
        "--tvm-round-interval",
        type=float,
        default=60,
        help="休息间隔（秒），控制不同TVM pass实验之间的等待时间。",
    )
    parser.add_argument(
        "--tensorrt-opt-tag",
        type=str,
        default="default",
        help="Name of the TensorRT optimization bucket (subdirectory under src/kernel/tensorrt/compiled).",
    )
    return parser.parse_args()


def _select_tvm_passes(raw_value: str):
    if not raw_value or raw_value.strip().lower() == "all":
        return list(TVM_PASS_ARTIFACTS.keys())

    selected = []
    for item in raw_value.split(","):
        name = item.strip().lower()
        if not name:
            continue
        selected.append(name)

    invalid = [name for name in selected if name not in TVM_PASS_ARTIFACTS]
    if invalid:
        available = ", ".join(sorted(TVM_PASS_ARTIFACTS))
        raise ValueError(f"Unknown TVM pass(es): {', '.join(invalid)}. Available: {available}")

    return selected



def check_privileges():
    """检查脚本是否以sudo权限运行"""
    if os.geteuid() != 0:
        print("错误：此脚本需要以sudo权限运行，以执行jetson_clocks和nsys剖析。")
        print("请使用 'sudo python3 run_profiling.py' 再次运行。")
        exit(1)


def run_all_tests(cli_args):
    """
    主函数：读取配置，循环执行所有后端的所有测试
    """
    # 1. 检查权限
    check_privileges()

    # 2. 创建报告与编译目录
    reports_path = pathlib.Path(REPORTS_DIR)
    reports_path.mkdir(exist_ok=True)
    TRT_COMPILED_ROOT.mkdir(parents=True, exist_ok=True)
    TVM_ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    for path in TVM_PASS_ARTIFACTS.values():
        path.mkdir(parents=True, exist_ok=True)

    # 3. 加载参数文件
    try:
        with open(PARAMS_FILE, 'r') as f:
            all_params = json.load(f)
    except FileNotFoundError:
        print(f"错误: 参数文件 '{PARAMS_FILE}' 未找到。")
        exit(1)

    # 4. 遍历所有后端
    pythonpath_value = _resolve_pythonpath()
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        tvm_passes = _select_tvm_passes(cli_args.tvm_passes)
    except ValueError as exc:
        print(f"错误: {exc}")
        exit(1)

    trt_artifact_dir = (TRT_COMPILED_ROOT / cli_args.tensorrt_opt_tag).resolve()
    trt_artifact_dir.mkdir(parents=True, exist_ok=True)

    for current_backend in BACKENDS_TO_TEST:
        print("\n" + "#"*80)
        print(f"## TESTING BACKEND: {current_backend.upper()} ##")
        print("#"*80)

        rounds = tvm_passes if current_backend == "tvm" else [None]
        round_count = len(rounds)

        for round_index, tvm_pass in enumerate(rounds):
            if current_backend == "tvm":
                artifact_dir = pathlib.Path(TVM_PASS_ARTIFACTS[tvm_pass]).resolve()
                if not artifact_dir.exists():
                    print(f"[Skip] Artifact directory missing for pass '{tvm_pass}': {artifact_dir}")
                    continue
                backend_dir = reports_path / "tvm" / f"tvm_{tvm_pass}"
                print(f"\n>>> Running TVM pass: {tvm_pass}")
            elif current_backend == "tensorrt":
                artifact_dir = trt_artifact_dir
                backend_dir = reports_path / "tensorrt" / cli_args.tensorrt_opt_tag
            else:
                artifact_dir = None
                backend_dir = reports_path / current_backend

            backend_dir.mkdir(parents=True, exist_ok=True)

            # 5. 遍历该后端下的所有算子类型和配置
            for op_type, configs in all_params.items():

                print("\n" + "="*60)
                print(f"OPERATOR TYPE: {op_type.upper()}")
                print("="*60)

                # 动态构建脚本路径
                if current_backend == "tvm":
                    script_path = f"src/kernel/tvm/{op_type}_tvm.py"
                else:
                    script_path = f"src/kernel/{current_backend}/{op_type}_{current_backend}.py"
                if not os.path.exists(script_path):
                    print(f"Warning: Script not found for {op_type} with backend {current_backend}. Skipping.")
                    continue

                for config in configs:
                    test_name = config.get("name", "test")
                    print(f"\n--- Running Test: [{test_name}] ---")

                    # 动态构造nsys报告文件名
                    report_filename = str(backend_dir / f"{current_backend}_{op_type}_{test_name}_nsys.nsys-rep")

                    pythonpath_arg = f"PYTHONPATH={pythonpath_value}" if pythonpath_value else "PYTHONPATH="
                    # 构造基础命令
                    # sudo -E nsys profile --trace=nvtx,cuda --soc-metrics=true --soc-metrics-set=file:../dram.config --soc-metrics-frequency=100000 -o gemm_baseline -f true
                    nsys_command = [
                        "sudo", "-E", NSYS_EXECUTABLE, "profile",
                        "--trace=nvtx,cuda",
                        "--soc-metrics=true",
                        "--soc-metrics-set=file:dram.config",
                        "--soc-metrics-frequency=100000",
                        "-o", report_filename,
                        "-f", "true",
                        "/usr/bin/env",
                        pythonpath_arg,
                        PYTHON_EXECUTABLE,
                        script_path,
                    ]

                    # TensorRT 仅加载已编译模型（不在线编译）
                    if current_backend == "tensorrt":
                        model_name = test_name
                        compiled_model_path = artifact_dir / f"{op_type}_{model_name}.pt"

                        if not compiled_model_path.exists():
                            print(
                                f"[Skip] Compiled model missing for {op_type}:{test_name} -> {compiled_model_path}. "
                                "Please run src/kernel/tensorrt/compile_all_trt.py first."
                            )
                            continue

                        nsys_command.extend(["--compiled_model_path", str(compiled_model_path)])
                    elif current_backend == "tvm":
                        lib_path = artifact_dir / f"{op_type}_{test_name}.so"
                        params_path = artifact_dir / f"{op_type}_{test_name}_params.npz"
                        if not (lib_path.exists() and params_path.exists()):
                            print(f"[Skip] TVM artifacts missing for {op_type}:{test_name} in {artifact_dir}.")
                            print("请先运行对应pass的TVM编译脚本。")
                            continue
                        nsys_command.extend(["--model_name", test_name, "--artifact_dir", str(artifact_dir)])

                    # 动态添加算子参数（跳过 name）
                    for key, value in config.items():
                        if key == "name":
                            continue
                        nsys_command.append(f"--{key}")
                        nsys_command.append(str(value))

                    # 执行命令
                    print(f"Executing: {' '.join(nsys_command)}")
                    try:
                        subprocess.run(nsys_command, check=True)
                        print(f"Successfully generated report: {report_filename}")
                    except subprocess.CalledProcessError as e:
                        print(f"Error profiling test [{test_name}]. Return code: {e.returncode}")
                    except FileNotFoundError:
                        print(f"Error: Command '{NSYS_EXECUTABLE}' or '{PYTHON_EXECUTABLE}' not found.")
                        print("Please check the paths in the script configuration section.")
                        exit(1)

            if current_backend == "tvm" and cli_args.tvm_round_interval > 0 and round_index < round_count - 1:
                print(f"\n等待 {cli_args.tvm_round_interval} 秒后继续下一轮TVM实验...")
                time.sleep(cli_args.tvm_round_interval)

    print("\nAll profiling finished!")


if __name__ == "__main__":
    args = _parse_cli_args()
    run_all_tests(args)