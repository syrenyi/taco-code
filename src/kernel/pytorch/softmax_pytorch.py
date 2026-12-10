import torch
import argparse
import torch.nn.functional as F


def create_model():
    """Softmax has no parameters; use a callable wrapper for consistent interface."""
    class _Softmax(torch.nn.Module):
        def forward(self, x):
            return F.softmax(x, dim=-1)
    return _Softmax()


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


def run_softmax(batch_size, heads, m, n, warm_up=10, num_runs=10):
    """Benchmark softmax over the last dimension for input [B, H, M, N]."""
    print("--- PyTorch Softmax Operator ---")
    print(f"Input: ({batch_size}, {heads}, {m}, {n}) dim=-1")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    x = torch.randn(batch_size, heads, m, n, device="cuda", dtype=torch.float16)
    model = create_model().cuda().half().eval()
    benchmark_model(model, x, warm_up, num_runs, "softmax_main_loop_pytorch")
    print("--- Test Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch Softmax Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--heads', type=int, required=True)
    parser.add_argument('--m', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_softmax(
        args.batch_size, args.heads, args.m, args.n,
        args.warm_up, args.num_runs
    )
