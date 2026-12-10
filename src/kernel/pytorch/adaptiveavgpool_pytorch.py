import torch
import argparse


def create_model(output_size: int) -> torch.nn.Module:
    return torch.nn.AdaptiveAvgPool2d((output_size, output_size))


def benchmark_model(model: torch.nn.Module, input_tensor: torch.Tensor, warm_up: int, num_runs: int, range_name: str):
    with torch.no_grad():
        for _ in range(warm_up):
            _ = model(input_tensor)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(range_name)
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(input_tensor)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


def run_adaptiveavgpool(batch_size, in_channels, height, width, output_size=1, warm_up=10, num_runs=10):
    print("--- PyTorch AdaptiveAvgPool2d Operator ---")
    print(f"Input: ({batch_size}, {in_channels}, {height}, {width}) -> output_size=({output_size},{output_size})")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")
    x = torch.randn(batch_size, in_channels, height, width, device="cuda", dtype=torch.float16)
    model = create_model(output_size).cuda().half().eval()
    benchmark_model(model, x, warm_up, num_runs, "adaptiveavgpool_main_loop_pytorch")
    print("--- Test Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch AdaptiveAvgPool2d Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--in_channels', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--output_size', type=int, default=1)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_adaptiveavgpool(
        args.batch_size, args.in_channels, args.height, args.width,
        args.output_size, args.warm_up, args.num_runs
    )
