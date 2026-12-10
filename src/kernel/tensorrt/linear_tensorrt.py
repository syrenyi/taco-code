import argparse
import torch
import torch_tensorrt  # Ensure TRT custom classes are registered for JIT load


def run_linear(
    batch_size: int,
    in_features: int,
    out_features: int,
    warm_up: int = 2,
    num_runs: int = 3,
    compiled_model_path: str = None,
):
    """
    Run Linear with a precompiled TensorRT TorchScript module.
    This runner DOES NOT compile on-the-fly anymore.
    """
    if not compiled_model_path:
        raise SystemExit("compiled_model_path is required for TensorRT run (precompiled-only).")

    print("--- TensorRT Linear Operator ---")
    print(f"Input: ({batch_size}, {in_features}) -> ({batch_size}, {out_features})")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")
    print(f"Loading precompiled TensorRT model: {compiled_model_path}")

    torch.backends.cudnn.benchmark = True
    model = torch.jit.load(compiled_model_path).cuda().half().eval()
    input_tensor = torch.randn(batch_size, in_features, device="cuda", dtype=torch.float16)

    # Warm-up
    torch.cuda.nvtx.range_push("linear_warmup_tensorrt")
    with torch.no_grad():
        for _ in range(max(0, warm_up)):
            _ = model(input_tensor)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    # Main loop
    torch.cuda.nvtx.range_push("linear_main_tensorrt")
    with torch.no_grad():
        for _ in range(max(0, num_runs)):
            _ = model(input_tensor)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TensorRT Linear Operator Benchmark (precompiled-only)",
        allow_abbrev=False,
    )
    parser.add_argument("--compiled_model_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--in_features", type=int, required=True)
    parser.add_argument("--out_features", type=int, required=True)
    parser.add_argument("--warm_up", type=int, default=2)
    parser.add_argument("--num_runs", type=int, default=3)
    args = parser.parse_args()

    run_linear(
        batch_size=args.batch_size,
        in_features=args.in_features,
        out_features=args.out_features,
        warm_up=args.warm_up,
        num_runs=args.num_runs,
        compiled_model_path=args.compiled_model_path,
    )