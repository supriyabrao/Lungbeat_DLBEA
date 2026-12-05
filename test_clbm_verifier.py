from pathlib import Path

import librosa
import pandas as pd

from arce.candidate_proposal import CandidateProposal
from arce.filter_clbm import CLBM
from arce.clbm_verifier import verify_candidates

AUDIO = r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR\H002_L1.wav"

MODEL = Path(
    "datasets/canonical_model/clbm.pkl"
)

REFERENCE = pd.read_csv(
    "datasets/canonical_features/canonical_features.csv"
)

FEATURE_COLUMNS = list(
    REFERENCE.drop(columns=["file"]).columns
)

audio, sr = librosa.load(
    AUDIO,
    sr=16000
)

generator = CandidateProposal()

candidate_df = generator.generate(
    audio,
    sr
)

clbm = CLBM(
    MODEL,
    FEATURE_COLUMNS
)

accepted = verify_candidates(
    audio,
    sr,
    candidate_df,
    clbm,
    FEATURE_COLUMNS
    
)

print()
print("=" * 60)
print("Accepted Candidates")
print("=" * 60)
print()

print(accepted.head())

print()
print("Accepted :", len(accepted))
print(accepted["score"].describe())
print(accepted["score"].min())
print(accepted["score"].max())