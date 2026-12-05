from pathlib import Path

from dlbea.logmel_generator import LogMelGenerator

generator = LogMelGenerator()

wav = Path(
    r"datasets/arce_cycles/COPD/H002_L1_C001.wav"
)

feature = generator.save(

    wav,

    "H002_L1_C001.npy"

)

print()

print("=" * 60)
print("DLBEA Log-Mel Generator")
print("=" * 60)

print()

print("Shape :", feature.shape)

print("Minimum :", feature.min())

print("Maximum :", feature.max())

print("Mean :", feature.mean())

print("Std :", feature.std())