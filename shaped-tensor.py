import torch
x = torch.arange(12)  # 一维，12 个元素             
a = x.view(3, 4)      # 变成3x4（要求内存连续）          
b = x.reshape(3, 4)   # 和view 类似，但内存不连续时也能用           
c = x.view(-1, 4)     # -1 自动推断为3(4的前一个)

print(x)
print(a)