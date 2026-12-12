import torch
import torch.nn as nn

# nn.Linear：大模型中用最多的层（Attention Q/K/V 投影、FFN）
linear = nn.Linear(512, 256)

#nn.Embedding：将 token id 映射为稠密向量（大模型第一层）
embedding = nn.Embedding(num_embeddings=50000, embedding_dim=768)


print(embedding(torch.tensor([0, 42])).shape)   
#nn.LayerNorm：Transformer 每个子层后都有，稳定训练
layer_norm = nn.LayerNorm(768)   #torch.Size([2, 768])

dropout = nn.Dropout(p=0.1)  # nn.Dropout：训练时随机丢弃神经元，model.eval()后自动关闭。主要用在model.train()