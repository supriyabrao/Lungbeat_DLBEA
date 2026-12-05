import torch

from dlbea.multihead_attention import MultiHeadAttentionBlock

model = MultiHeadAttentionBlock()

x = torch.randn(
    8,
    16,
    256
)

y, w = model(x)

print()

print("Input :", x.shape)

print("Output :", y.shape)

print("Attention :", w.shape)