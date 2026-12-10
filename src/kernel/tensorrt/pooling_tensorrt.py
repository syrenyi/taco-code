import argparse
import torch
import torch_tensorrt  # Ensure TRT custom classes are registered for JIT load


def run_pooling(
    batch_size: int,
    in_channels: int,
    height: int,
    width: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    warm_up: int = 2,
    num_runs: int = 3,
    compiled_model_path: str = None,
):
    """
    Run MaxPool2d with a precompiled TensorRT TorchScript module.
    This runner DOES NOT compile on-the-fly anymore.
    """
    if not compiled_model_path:
        raise SystemExit("compiled_model_path is required for TensorRT run (precompiled-only).")

    print("--- TensorRT MaxPool2d Operator ---")
    print(f"Input: ({batch_size}, {in_channels}, {height}, {width}), Kernel: {kernel_size}, Stride: {stride}, Padding: {padding}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")
    print(f"Loading precompiled TensorRT model: {compiled_model_path}")

    torch.backends.cudnn.benchmark = True
    model = torch.jit.load(compiled_model_path).cuda().half().eval()
    input_tensor = torch.randn(batch_size, in_channels, height, width, device="cuda", dtype=torch.float16)

    # Warm-up
    torch.cuda.nvtx.range_push("pooling_warmup_tensorrt")
    with torch.no_grad():
        for _ in range(max(0, warm_up)):
            _ = model(input_tensor)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    # Main loop
    torch.cuda.nvtx.range_push("pooling_main_tensorrt")
    with torch.no_grad():
        for _ in range(max(0, num_runs)):
            _ = model(input_tensor)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TensorRT Pooling Operator Benchmark (precompiled-only)",
        allow_abbrev=False,
    )
    parser.add_argument("--compiled_model_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--in_channels", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--kernel_size", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--padding", type=int, default=0)
    parser.add_argument("--warm_up", type=int, default=2)
    parser.add_argument("--num_runs", type=int, default=3)
    args = parser.parse_args()

    run_pooling(
        batch_size=args.batch_size,
        in_channels=args.in_channels,
        height=args.height,
        width=args.width,
        kernel_size=args.kernel_size,
        stride=args.stride,
        padding=args.padding,
        warm_up=args.warm_up,
        num_runs=args.num_runs,
        compiled_model_path=args.compiled_model_path,
    )