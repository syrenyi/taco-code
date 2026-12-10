import torch
import argparse
import time

def run_conv2d(batch_size, in_channels, height, width, out_channels, kernel_size, stride, padding, groups=1, warm_up=10, num_runs=10):
    """
    执行Conv2d算子的预热和基准测试
    """
    print(f"--- PyTorch_compile Conv2d Operator ---")
    print(f"Input: ({batch_size}, {in_channels}, {height}, {width})")
    print(f"Params: Out={out_channels}, Kernel={kernel_size}, Stride={stride}, Padding={padding}, Groups={groups}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    # 1. 创建输入数据和模型
    input_tensor = torch.randn(batch_size, in_channels, height, width).cuda().half()
    model = torch.nn.Conv2d(
        in_channels, out_channels, kernel_size, 
        stride=stride, padding=padding, groups=groups
    ).cuda().half()

    model = torch.compile(model)

    # 2. 预热
    for _ in range(warm_up):
        _ = model(input_tensor)
    torch.cuda.synchronize()

    # 3. 正式测试
    torch.cuda.nvtx.range_push("conv2d_main_loop_torchcompile")
    
    for _ in range(num_runs):
        _ = model(input_tensor)
        
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch_compile Conv2d Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--in_channels', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--out_channels', type=int, required=True)
    parser.add_argument('--kernel_size', type=int, required=True)
    parser.add_argument('--stride', type=int, required=True)
    parser.add_argument('--padding', type=int, required=True)
    parser.add_argument('--groups', type=int, default=1)
    args = parser.parse_args()

    run_conv2d(
        args.batch_size, args.in_channels, args.height, args.width,
        args.out_channels, args.kernel_size, args.stride, args.padding, args.groups
    )