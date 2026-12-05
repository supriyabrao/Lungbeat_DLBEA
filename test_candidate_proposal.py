from pathlib import Path
import librosa

from arce.candidate_proposal import CandidateProposal

AUDIO = r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR\H002_L1.wav"

audio, sr = librosa.load(
    AUDIO,
    sr=16000
)

generator = CandidateProposal()

df = generator.generate(
    audio,
    sr
)

print("=" * 60)
print("Candidate Proposal Generator")
print("=" * 60)

print()

print("Candidates :", len(df))

print()

print(df.head())

print()

print(df.tail())