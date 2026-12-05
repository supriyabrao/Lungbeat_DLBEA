from torch.utils.data import DataLoader

from dlbea.dataset import DLBEADataset

dataset = DLBEADataset(
    "datasets/train.csv"
)

print("=" * 60)
print("DLBEA Dataset")
print("=" * 60)
print()

print("Training Samples :", len(dataset))

feature, label = dataset[0]

print()
print("Feature Shape :", feature.shape)
print("Label :", label)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

x, y = next(iter(loader))

print()
print("Batch Shape :", x.shape)
print("Batch Labels :", y)