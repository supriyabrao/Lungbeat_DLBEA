from pathlib import Path

print("=" * 80)
print("TRAINED MODEL FILES")
print("=" * 80)

# Change this if your models are in a different folder
ROOT = Path(r"C:\Users\supri\Desktop")

extensions = ["*.pth", "*.pt", "*.ckpt"]

model_files = []

for ext in extensions:
    model_files.extend(ROOT.rglob(ext))

print(f"\nTotal model files found: {len(model_files)}\n")

for f in sorted(model_files):
    print(f)