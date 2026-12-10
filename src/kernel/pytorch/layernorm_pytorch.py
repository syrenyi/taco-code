import torch
import argparse


def create_model(hidden_dim: int) -> torch.nn.Module:
    return torch.nn.LayerNorm(hidden_dim)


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


def run_layernorm(batch_size, seq_len, hidden_dim, warm_up=10, num_runs=10):
    print("--- PyTorch LayerNorm Operator ---")
    print(f"Input: ({batch_size}, {seq_len}, {hidden_dim})")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")
    x = torch.randn(batch_size, seq_len, hidden_dim, device="cuda", dtype=torch.float16)
    model = create_model(hidden_dim).cuda().half().eval()
    benchmark_model(model, x, warm_up, num_runs, "layernorm_main_loop_pytorch")
    print("--- Test Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch LayerNorm Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--seq_len', type=int, required=True)
    parser.add_argument('--hidden_dim', type=int, required=True)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_layernorm(
        args.batch_size, args.seq_len, args.hidden_dim,
        args.warm_up, args.num_runs
    )
