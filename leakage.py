import pandas as pd, re
tr = pd.read_csv("datasets/train.csv"); te = pd.read_csv("datasets/test.csv")
for d in (tr, te):
    d["recording"] = d.feature_path.str.extract(r"([^/\\]+)_C\d{3}\.npy$")[0]
print("test beats whose recording is also in train:", te.recording.isin(tr.recording).mean())