"""
============================================================
ARCE V5

Smart Non-Maximum Suppression (SNMS)

Author : Supriya Rao
============================================================
"""

import pandas as pd
from pathlib import Path

INPUT = Path("candidate_scores.csv")
OUTPUT = Path("final_respiratory_cycles.csv")

# Candidate A and B are considered duplicates if
# more than 70% of the smaller window overlaps
OVERLAP_THRESHOLD = 0.50

print("=" * 60)
print("Smart Non-Maximum Suppression")
print("=" * 60)

df = pd.read_csv(INPUT)

# Highest CRCS first
df = df.sort_values(
    by="crcs",
    ascending=False
).reset_index(drop=True)


def overlap_ratio(a_start, a_end, b_start, b_end):
    """
    Overlap relative to the shorter interval
    """

    intersection = max(
        0,
        min(a_end, b_end) - max(a_start, b_start)
    )

    len_a = a_end - a_start
    len_b = b_end - b_start

    shorter = min(len_a, len_b)

    if shorter <= 0:
        return 0

    return intersection / shorter


selected = []

for _, row in df.iterrows():

    keep = True

    for chosen in selected:

        overlap = overlap_ratio(
            row.start_time,
            row.end_time,
            chosen["start_time"],
            chosen["end_time"]
        )

        if overlap >= OVERLAP_THRESHOLD:

            keep = False
            break

    if keep:

        selected.append(row)


result = pd.DataFrame(selected)

result.to_csv(
    OUTPUT,
    index=False
)

print()

print("Candidates Before :", len(df))
print("Candidates After  :", len(result))

print()

print(
    result[
        [
            "candidate_id",
            "start_time",
            "end_time",
            "crcs"
        ]
    ]
)

print()

print("Saved")
print(OUTPUT)

print("=" * 60)