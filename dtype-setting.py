import torch
x_fp32 = torch.randn(1000, 1000, dtype=torch.float32)   # 4 bytes/element
x_bf16 = torch.randn(1000, 1000, dtype=torch.bfloat16)  # 2 bytes/element
print(f"fp32: {x_fp32.nelement() * x_fp32.element_size() / 1024:.0f} KB")  # 3906 KB
print(f"bf16: {x_bf16.nelement() * x_bf16.element_size() / 1024:.0f} KB")  # 1953 KB
x = torch.randn(3, 4)          # 默认fp32               
x_half = x.half()              # 转fp16                     
x_bf16 = x.to(torch.bfloat16)  # 转bf16       

#tips:fp32像高清照片，又大又清晰；fp16像压缩照片，体积减半但偶尔”失真”（溢出）；bf16是聪明的压缩，体积和fp16一样小，但”失真”概率大大降低。