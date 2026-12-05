import pandas as pd

df = pd.read_csv(
    "datasets/logmel/master_dataset.csv"
)

print()

print("=" * 60)
print("MASTER DATASET")
print("=" * 60)

print()

print(df.head())

print()

print(df["label"].value_counts())

print()

print("Total Samples :", len(df))