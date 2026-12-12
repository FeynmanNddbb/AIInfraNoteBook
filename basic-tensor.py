import torch
import numpy as np

a = torch.tensor([1.0, 2.0, 3.0])  #列表        
zeros = torch.zeros(3, 4)          #全零          
ones = torch.ones(2, 3, 4)         #全1

x = torch.randn(3, 4)              #3x4
y = torch.zeros_like(x)            #形状一样的0         
t = torch.from_numpy(np.array([1.0, 2.0]))   # 从NumPy转换（共享内存）

print(x)
print(y)