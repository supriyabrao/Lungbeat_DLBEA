import torch

from dlbea.model import DLBEA

model = DLBEA(
    num_classes=3
)

x = torch.randn(
    2,
    1,
    128,
    128
)

y = model(x)

print()

print("=" * 60)
print("DLBEA Model")
print("=" * 60)

print()

print("Input :", x.shape)

print("Output :", y.shape)

print()

print(y)