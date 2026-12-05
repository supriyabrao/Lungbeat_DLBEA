"""
============================================================
ARCE

Respiratory Region Merger (RRM)

Author : Supriya Rao
============================================================
"""

import pandas as pd


def merge_regions(
    regions_df,
    min_gap=0.30,
    min_duration=0.40
):
    """
    Merge nearby respiratory activity regions.

    Parameters
    ----------
    regions_df : pandas.DataFrame
        Columns:
        start_time
        end_time
        duration

    Returns
    -------
    pandas.DataFrame
    """

    if len(regions_df) == 0:
        return regions_df

    # Convert DataFrame to list of tuples
    regions = list(
        zip(
            regions_df["start_time"],
            regions_df["end_time"]
        )
    )

    merged = []

    current_start, current_end = regions[0]

    for start, end in regions[1:]:

        gap = start - current_end

        if gap <= min_gap:

            current_end = max(
                current_end,
                end
            )

        else:

            duration = current_end - current_start

            if duration >= min_duration:

                merged.append([
                    current_start,
                    current_end,
                    duration
                ])

            current_start = start
            current_end = end

    duration = current_end - current_start

    if duration >= min_duration:

        merged.append([
            current_start,
            current_end,
            duration
        ])

    return pd.DataFrame(
        merged,
        columns=[
            "start_time",
            "end_time",
            "duration"
        ]
    )