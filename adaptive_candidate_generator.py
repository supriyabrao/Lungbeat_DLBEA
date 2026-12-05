"""
============================================================
ARCE V5

Adaptive Candidate Generator (ACG)

Author : Supriya Rao
============================================================
"""

import pandas as pd

from pathlib import Path

# ----------------------------------------------------------
# Generate adaptive candidate windows
# ----------------------------------------------------------

def generate_candidates(regions,
                        min_window=1.5,
                        max_window=3.0,
                        step=0.5,
                        overlap=0.25):

    candidates = []

    candidate_id = 1

    window_sizes = []

    w = min_window

    while w <= max_window + 1e-6:
        window_sizes.append(round(w, 2))
        w += step

    for region_id, (region_start, region_end) in enumerate(regions, start=1):

        region_length = region_end - region_start

        for window in window_sizes:

            if region_length < window:
                continue

            stride = window * (1 - overlap)

            start = region_start

            while start + window <= region_end:

                end = start + window

                candidates.append({

                    "candidate_id":
                        f"C{candidate_id:05d}",

                    "region_id":
                        region_id,

                    "start_time":
                        round(start, 3),

                    "end_time":
                        round(end, 3),

                    "duration":
                        round(window, 3)

                })

                candidate_id += 1

                start += stride

    return pd.DataFrame(candidates)


# ----------------------------------------------------------
# Example
# ----------------------------------------------------------

if __name__ == "__main__":

    merged_regions = [

        (0.8, 6.2),

        (9.0, 12.8),

        (18.5, 22.4)

    ]

    df = generate_candidates(merged_regions)

    print()

    print("="*60)

    print("Adaptive Candidate Generator")

    print("="*60)

    print()

    print("Merged Regions :", len(merged_regions))

    print("Candidates Generated :", len(df))

    print()

    print(df.head(20))

    output = Path("candidate_manifest.csv")

    df.to_csv(output, index=False)

    print()

    print("Manifest Saved")

    print(output)

    print()

    print("="*60)