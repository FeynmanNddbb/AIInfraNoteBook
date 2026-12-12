import torch

w = torch.tensor([0.0], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)

x_train = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_train = torch.tensor([3.0, 5.0, 7.0, 9.0])

optimizer = torch.optim.SGD([w, b], lr=0.05)

for epoch in range(100):
    optimizer.zero_grad()#
    loss = ((w * x_train + b - y_train) ** 2).mean()
    loss.backward()
#    with torch.no_grad():
#        w -= 0.05 * w.grad
#        b -= 0.05 * b.grad  #0.05为学习率，初始0.01效果有点差
#    w.grad.zero_()
#    b.grad.zero_()
    optimizer.step()#
print(f"学到的模型: y = {w.item():.2f}x + {b.item():.2f}")# 输出接近y = 2.00x + 1.00



#tips:PyTorch默认累加梯度，不自动清零。就像一个计数器，每次backward都往上加。标准训练循环里，每个step开始前必须清零—一否则上一轮梯度会混进来。
#这个设计是有意为之的——梯度累积是显存不足时模拟大 batch 的常用技巧