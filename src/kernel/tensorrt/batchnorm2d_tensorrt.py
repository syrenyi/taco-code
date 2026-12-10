import argparse
import torch
import torch_tensorrt


def run_batchnorm2d_trt(batch_size, in_channels, height, width, eps, momentum, compiled_model_path: str, warm_up=2, num_runs=3):
    print("--- TensorRT BatchNorm2d Operator ---")
    print(f"Input: ({batch_size}, {in_channels}, {height}, {width}) eps={eps}, momentum={momentum}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    x = torch.randn(batch_size, in_channels, height, width, device="cuda", dtype=torch.float16)
    model = torch.jit.load(compiled_model_path).cuda().half().eval()

    for _ in range(warm_up):
        _ = model(x)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("batchnorm2d_main_loop_tensorrt")
    for _ in range(num_runs):
        _ = model(x)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TensorRT BatchNorm2d Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--in_channels', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--eps', type=float, default=1e-5)
    parser.add_argument('--momentum', type=float, default=0.1)
    parser.add_argument('--compiled_model_path', type=str, required=True)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_batchnorm2d_trt(
        args.batch_size, args.in_channels, args.height, args.width,
        args.eps, args.momentum, args.compiled_model_path, args.warm_up, args.num_runs
    )
