import torch
import torchvision.models as models

# 1. 定义模型字典
model_dict = {
    "AlexNet": models.alexnet(weights=None),
    "GoogleNet": models.googlenet(weights=None, aux_logits=False),
    "MobileNet_V2": models.mobilenet_v2(weights=None),
    "ResNet18": models.resnet18(weights=None),
    "ResNet34": models.resnet34(weights=None),
    "ResNet50": models.resnet50(weights=None),
    "ShuffleNet_V2": models.shufflenet_v2_x1_0(weights=None),
    "SqueezeNet1_1": models.squeezenet1_1(weights=None),
    "VGG11": models.vgg11(weights=None),
    "VGG16": models.vgg16(weights=None),
    "VGG19": models.vgg19(weights=None),
}

# 2. 打印每个模型的算子结构和参数统计
print(f"{'Model Name':<20} | {'Total Parameters':<15} | {'Layers (Brief Summary)'}")
print("-" * 80)

for name, model in model_dict.items():
    # 计算总参数量
    total_params = sum(p.numel() for p in model.parameters())
    
    # 打印概览
    print(f"{name:<20} | {total_params:<15,} | 查看下方详细结构")
    
    # --- 如果你想看具体的算子结构，请取消下面两行的注释 ---
    print(f"\n=== Structure of {name} ===")
    print(model) 
    print("="*30 + "\n")