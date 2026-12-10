import argparse
import torch
import torch_tensorrt


def run_layernorm_trt(batch_size, seq_len, hidden_dim, compiled_model_path: str, warm_up=2, num_runs=3):
    print("--- TensorRT LayerNorm Operator ---")
    print(f"Input: ({batch_size}, {seq_len}, {hidden_dim})")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    x = torch.randn(batch_size, seq_len, hidden_dim, device="cuda", dtype=torch.float16)
    model = torch.jit.load(compiled_model_path).cuda().half().eval()

    for _ in range(warm_up):
        _ = model(x)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("layernorm_main_loop_tensorrt")
    for _ in range(num_runs):
        _ = model(x)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="TensorRT LayerNorm Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--seq_len', type=int, required=True)
    parser.add_argument('--hidden_dim', type=int, required=True)
    parser.add_argument('--compiled_model_path', type=str, required=True)
    parser.add_argument('--warm_up', type=int, default=2)
    parser.add_argument('--num_runs', type=int, default=3)
    args = parser.parse_args()

    run_layernorm_trt(
        args.batch_size, args.seq_len, args.hidden_dim,
        args.compiled_model_path, args.warm_up, args.num_runs
    )
