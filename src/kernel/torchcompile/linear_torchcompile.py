import torch
import argparse
import time

def run_linear(batch_size, in_features, out_features, warm_up=10, num_runs=10):
    """
    执行Linear算子的预热和基准测试
    """
    print(f"--- PyTorch_compile Linear Operator ---")
    print(f"Batch Size: {batch_size}, In Features: {in_features}, Out Features: {out_features}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")
    
    # 1. 创建输入数据和模型
    # 使用FP16以充分利用Jetson的Tensor Core
    input_tensor = torch.randn(batch_size, in_features).cuda().half()
    model = torch.nn.Linear(in_features, out_features).cuda().half()
    model = torch.compile(model)

    # 2. 预热（Warm-up）
    # 确保GPU达到稳定频率，缓存已预热
    for _ in range(warm_up):
        _ = model(input_tensor)
    torch.cuda.synchronize()

    # 3. 正式测试
    # 使用NVTX标记，方便在Nsight Systems中分析
    torch.cuda.nvtx.range_push("linear_main_loop_torchcompile")
    
    for _ in range(num_runs):
        _ = model(input_tensor)
        
    torch.cuda.synchronize() # 关键：等待所有CUDA核心完成工作
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch_compile Linear Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--in_features', type=int, required=True, help='Input features')
    parser.add_argument('--out_features', type=int, required=True, help='Output features')
    args = parser.parse_args()

    run_linear(args.batch_size, args.in_features, args.out_features)