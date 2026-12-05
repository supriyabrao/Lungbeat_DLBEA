"""
============================================================
ARCE V5

Canonical Respiratory Cycle Score (CRCS)

Version 2

Group-wise Scoring

Author : Supriya Rao
============================================================
"""

import json
import math

from config import *

# ============================================================
# LOAD CANONICAL PROFILE
# ============================================================

PROFILE_FILE = (
    DATASET_DIR
    / "canonical_profile"
    / "canonical_profile.json"
)

with open(PROFILE_FILE, "r") as f:

    profile = json.load(f)

# ============================================================
# FEATURE GROUPS
# ============================================================

TEMPORAL = [

    "duration",

    "rms",

    "energy",

    "peak",

    "crest_factor"

]

STATISTICAL = [

    "mean",

    "std",

    "zcr",

    "skewness",

    "kurtosis"

]

SPECTRAL = [

    "centroid",

    "bandwidth",

    "rolloff",

    "flatness",

    "contrast"

]

CEPSTRAL = []

for i in range(1,14):

    CEPSTRAL.append(f"mfcc_mean_{i}")

    CEPSTRAL.append(f"mfcc_std_{i}")

# ============================================================
# FEATURE SIMILARITY
# ============================================================

def feature_similarity(feature, value):

    mean = profile[feature]["mean"]

    std = profile[feature]["std"]

    if std < 1e-8:

        return 100

    similarity = math.exp(

        -((value-mean)**2)/(2*std*std)

    )

    return similarity*100

# ============================================================
# GROUP SCORE
# ============================================================

def group_score(group, features):

    scores=[]

    for feature in group:

        scores.append(

            feature_similarity(

                feature,

                features[feature]

            )

        )

    return sum(scores)/len(scores)

# ============================================================
# FINAL CRCS
# ============================================================

def compute_crcs(features):

    temporal = group_score(

        TEMPORAL,

        features

    )

    statistical = group_score(

        STATISTICAL,

        features

    )

    spectral = group_score(

        SPECTRAL,

        features

    )

    cepstral = group_score(

        CEPSTRAL,

        features

    )

    final = (

        0.25*temporal +

        0.20*statistical +

        0.25*spectral +

        0.30*cepstral

    )

    return {

        "temporal":temporal,

        "statistical":statistical,

        "spectral":spectral,

        "cepstral":cepstral,

        "crcs":final

    }

# ============================================================
# TEST
# ============================================================

if __name__=="__main__":

    sample={}

    for feature in profile:

        sample[feature]=profile[feature]["mean"]

    result=compute_crcs(sample)

    print("="*60)

    print("Canonical Respiratory Cycle Score")

    print("="*60)

    print()

    print("Temporal    :",round(result["temporal"],2))

    print("Statistical :",round(result["statistical"],2))

    print("Spectral    :",round(result["spectral"],2))

    print("Cepstral    :",round(result["cepstral"],2))

    print()

    print("Final CRCS  :",round(result["crcs"],2))