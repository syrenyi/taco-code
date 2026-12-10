import torch
import argparse


def create_model(kernel_size: int, stride: int, padding: int) -> torch.nn.Module:
    return torch.nn.MaxPool2d(kernel_size, stride=stride, padding=padding)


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


def run_pooling(batch_size, in_channels, height, width, kernel_size, stride, padding, warm_up=10, num_runs=10):
    print(f"--- PyTorch MaxPool2d Operator ---")
    print(f"Input: ({batch_size}, {in_channels}, {height}, {width})")
    print(f"Params: Kernel={kernel_size}, Stride={stride}, Padding={padding}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    input_tensor = torch.randn(batch_size, in_channels, height, width, device="cuda", dtype=torch.float16)
    model = create_model(kernel_size, stride, padding).cuda().half().eval()
    benchmark_model(model, input_tensor, warm_up, num_runs, "pooling_main_loop_pytorch")
    print("--- Test Finished ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch Pooling Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--in_channels', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--kernel_size', type=int, required=True)
    parser.add_argument('--stride', type=int, required=True)
    parser.add_argument('--padding', type=int, required=True)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_pooling(
        args.batch_size, args.in_channels, args.height, args.width,
        args.kernel_size, args.stride, args.padding, args.warm_up, args.num_runs
    )