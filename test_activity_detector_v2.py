import librosa

from arce.activity_detector_v2 import detect_activity

AUDIO = r"C:\Users\supri\Desktop\obstructive_a\2\RespiratoryDatabase@TR\H002_L1.wav"

audio, sr = librosa.load(
    AUDIO,
    sr=16000,
    mono=True
)

regions = detect_activity(audio, sr)

print("=" * 60)
print("ARCE Activity Detector V2")
print("=" * 60)

print("\nDetected Regions\n")
print(regions)

print("\nNumber of Regions :", len(regions))