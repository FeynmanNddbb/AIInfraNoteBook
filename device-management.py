import torch
print(torch.cuda.is_available())    # GPU 是否可用        
x = torch.randn(3, 4)              
x_gpu = x.to('cuda')                # CPU → GPU（推荐写法）        
x_gpu = x.cuda()                    # CPU → GPU         
x_cpu = x_gpu.cpu()                 # GPU → CPU         

# 直接在GPU 上创建（避免多余的搬运）
x_gpu = torch.randn(3, 4, device='cuda')

#tips:CPU-GPU数据搬运走PCle总线，带宽远低于GPU显存带宽。频繁的.cpu和.cuda调用往往是隐蔽的性能瓶颈。