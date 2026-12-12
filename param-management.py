import torch.nn as nn
model = nn.Linear(10, 5)
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")   # weight: [5, 10], bias: [5]

# 统计参数量（AI Infra 中非常常用）
total_params = sum(p.numel() for p in model.parameters()) # 55
print(f"参数量: {total_params}")       


# state_dict 用于保存和加载模型
print(model.state_dict().keys())       # odict_keys(['weight', 'bias'])