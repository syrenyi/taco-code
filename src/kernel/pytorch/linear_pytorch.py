import torch
import torch.nn as nn
import argparse



def create_model(in_features: int, out_features: int) -> torch.nn.Module:
    """Factory function returning an FP16-consistent Linear layer."""
    return torch.nn.Linear(in_features, out_features, bias=False)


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


def run_linear(batch_size, in_features, out_features, warm_up=10, num_runs=10):
    print("--- PyTorch Linear Operator ---")
    print(f"Batch Size: {batch_size}, In Features: {in_features}, Out Features: {out_features}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    input_tensor = torch.randn(batch_size, in_features, device="cuda", dtype=torch.float16)
    model = create_model(in_features, out_features).cuda().half().eval()
    benchmark_model(model, input_tensor, warm_up, num_runs, "linear_main_loop_pytorch")
    print("--- Test Finished ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch Linear Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--in_features', type=int, required=True, help='Input features')
    parser.add_argument('--out_features', type=int, required=True, help='Output features')
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_linear(args.batch_size, args.in_features, args.out_features, args.warm_up, args.num_runs)