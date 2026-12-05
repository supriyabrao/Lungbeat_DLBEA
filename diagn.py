"""
make_grouped_folds.py
Grouped (patient-level where possible) 5-fold split for the obstructive branch.

Input : datasets/train.csv, datasets/validation.csv, datasets/test.csv  (old split; columns: feature_path, label)
Output: datasets/folds/fold{k}_{train,validation,test}.csv   (k = 1..5)
        datasets/master_with_groups.csv
        datasets/folds/split_report.txt
"""
import os, re, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS = 5
DATA = "datasets"
OUT = os.path.join(DATA, "folds")
os.makedirs(OUT, exist_ok=True)

report = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); report.append(s)

# ------------------------------------------------------------------ 1. load all beats
old = {n: pd.read_csv(os.path.join(DATA, f"{n}.csv")) for n in ("train", "validation", "test")}
df = pd.concat(old.values(), ignore_index=True)
assert {"feature_path", "label"} <= set(df.columns), "need columns feature_path and label"

# recording name = file name without the _C001 beat suffix
df["recording"] = df.feature_path.str.extract(r"([^/\\]+)_C\d{3}\.npy$")[0]
assert df.recording.notna().all(), "some feature_path values do not match <recording>_C###.npy"

# ------------------------------------------------------------------ 2. subject / group mapping
def subj(r):
    m = re.match(r"^(H\d+)_[LR]\d$", r)                         # RespiratoryDatabase@TR: H002_L1 -> H002
    if m: return m.group(1)
    m = re.match(r"^(\d{3})_", r)                                # ICBHI: 101_... -> ICBHI_101
    if m: return "ICBHI_" + m.group(1)
    m = re.match(r"^P(\d+)(COPD|Asthma|Wheezing|Healthy)", r)    # asthma-detection dataset: P14COPDMc_106
    if m:                                                        # numbers repeat across classes -> key = class + number
        cls = "Asthma" if m.group(2) in ("Asthma", "Wheezing") else m.group(2)
        return f"AD_{cls}_P{m.group(1)}"
    return r                                                     # fallback: recording is the group

df["group"] = df.recording.map(subj)
df["fallback"] = df.group == df.recording
df.to_csv(os.path.join(DATA, "master_with_groups.csv"), index=False)

log(f"Beats: {len(df)}   recordings: {df.recording.nunique()}   groups: {df.group.nunique()}")
log("Fallback beats (group == recording):", int(df.fallback.sum()))
log("\nGroups per class (need >= 5 for 5 folds):")
log(df.groupby("label").group.nunique().to_string())
log("\nLargest groups (beats):")
log(df.groupby("group").size().sort_values(ascending=False).head(10).to_string())
if df.fallback.any():
    log("\nExample fallback recordings (no patient ID parsed):")
    for lab in df.label.unique():
        ex = df[(df.label == lab) & df.fallback].recording.drop_duplicates().head(5).tolist()
        if ex: log(" ", lab, ex)

min_groups = df.groupby("label").group.nunique().min()
if min_groups < N_FOLDS:
    sys.exit(f"ERROR: a class has only {min_groups} groups; cannot make {N_FOLDS} grouped folds.")

# ------------------------------------------------------------------ 3. audit of the OLD split (for Table 7)
tr, te = old["train"].copy(), old["test"].copy()
for d_ in (tr, te):
    d_["recording"] = d_.feature_path.str.extract(r"([^/\\]+)_C\d{3}\.npy$")[0]
    d_["group"] = d_.recording.map(subj)
log("\n--- Audit of the old random split ---")
log(f"test beats sharing a recording with train: {te.recording.isin(tr.recording).mean():.3f}")
log(f"test beats sharing a patient/group with train: {te.group.isin(tr.group).mean():.3f}")

# ------------------------------------------------------------------ 4. grouped stratified folds
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_id = np.full(len(df), -1)
for k, (_, idx) in enumerate(sgkf.split(df, df.label, groups=df.group)):
    fold_id[idx] = k
df["fold"] = fold_id
assert (df.fold >= 0).all()

# fold k: test = k, validation = (k+1) % 5, train = the other three folds
summary = []
for k in range(N_FOLDS):
    v = (k + 1) % N_FOLDS
    te_k = df[df.fold == k]
    va_k = df[df.fold == v]
    tr_k = df[~df.fold.isin([k, v])]

    # leakage checks: no group and no recording shared between partitions
    for a, b, na, nb in ((tr_k, va_k, "train", "val"), (tr_k, te_k, "train", "test"), (va_k, te_k, "val", "test")):
        assert not set(a.group) & set(b.group), f"fold {k+1}: group overlap {na}/{nb}"
        assert not set(a.recording) & set(b.recording), f"fold {k+1}: recording overlap {na}/{nb}"
    for name, part in (("train", tr_k), ("validation", va_k), ("test", te_k)):
        missing = set(df.label) - set(part.label)
        if missing:
            log(f"WARNING fold {k+1} {name}: class(es) missing {missing}")
        part[["feature_path", "label"]].to_csv(os.path.join(OUT, f"fold{k+1}_{name}.csv"), index=False)

    log(f"\nFold {k+1}: train {len(tr_k)} | val {len(va_k)} | test {len(te_k)} | test groups {te_k.group.nunique()}")
    log("  test class counts:", te_k.label.value_counts().to_dict())
    log("  val  class counts:", va_k.label.value_counts().to_dict())
    summary.append((k + 1, len(tr_k), len(va_k), len(te_k), te_k.group.nunique()))

log("\nNo group or recording overlap between train/val/test in any fold.")
if df.fallback.any():
    log(f"NOTE: {int(df.fallback.sum())} beats use recording as group (no patient ID parsed). "
        "Patient-level independence is NOT guaranteed for them; state this in Table 4 and the Limitations.")

with open(os.path.join(OUT, "split_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print(f"\nSaved fold CSVs and split_report.txt in {OUT}")