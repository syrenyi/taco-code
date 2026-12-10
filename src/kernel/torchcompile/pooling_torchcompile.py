import torch
import argparse
import time

def run_pooling(batch_size, in_channels, height, width, kernel_size, stride, padding, warm_up=10, num_runs=10):
    """
    执行MaxPool2d算子的预热和基准测试
    """
    print(f"--- PyTorch_compile MaxPool2d Operator ---")
    print(f"Input: ({batch_size}, {in_channels}, {height}, {width})")
    print(f"Params: Kernel={kernel_size}, Stride={stride}, Padding={padding}")
    print(f"Warm-up: {warm_up} runs, Main Test: {num_runs} runs")

    # 1. 创建输入数据和模型
    input_tensor = torch.randn(batch_size, in_channels, height, width).cuda().half()
    # 这里我们使用 MaxPool2d，您也可以改为 AvgPool2d
    model = torch.nn.MaxPool2d(
        kernel_size, stride=stride, padding=padding
    ).cuda().half()
    model = torch.compile(model)

    # 2. 预热
    for _ in range(warm_up):
        _ = model(input_tensor)
    torch.cuda.synchronize()

    # 3. 正式测试
    torch.cuda.nvtx.range_push("pooling_main_loop_torchcompile")
    
    for _ in range(num_runs):
        _ = model(input_tensor)
        
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("--- Test Finished ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch_compile Pooling Operator Benchmark")
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--in_channels', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--kernel_size', type=int, required=True)
    parser.add_argument('--stride', type=int, required=True)
    parser.add_argument('--padding', type=int, required=True)
    args = parser.parse_args()

    run_pooling(
        args.batch_size, args.in_channels, args.height, args.width,
        args.kernel_size, args.stride, args.padding
    )