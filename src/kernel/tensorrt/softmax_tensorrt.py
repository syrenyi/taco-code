import argparse
import torch
import torch_tensorrt


def run_softmax_trt(batch_size, heads, m, n, compiled_model_path: str, warm_up=2, num_runs=3):
    print("--- TensorRT Softmax Operator ---")
    print(f"Input: ({batch_size}, {heads}, {m}, {n}) dim=-1")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    x = torch.randn(batch_size, heads, m, n, device="cuda", dtype=torch.float16)
    model = torch.jit.load(compiled_model_path).cuda().half().eval()

    for _ in range(warm_up):
        _ = model(x)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("softmax_main_loop_tensorrt")
    for _ in range(num_runs):
        _ = model(x)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TensorRT Softmax Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--heads', type=int, required=True)
    parser.add_argument('--m', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--compiled_model_path', type=str, required=True)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_softmax_trt(
        args.batch_size, args.heads, args.m, args.n,
        args.compiled_model_path, args.warm_up, args.num_runs
    )
