import os
import soundfile as sf
import pandas as pd

ROOT = r"D:\infectious\CoronaHack-Respiratory-Sound-Dataset"

results = []

for root, dirs, files in os.walk(ROOT):
    wav_files = [f for f in files if f.lower().endswith(".wav")]

    for file in wav_files:
        path = os.path.join(root, file)

        try:
            info = sf.info(path)

            results.append({
                "Class": os.path.basename(root),
                "File": file,
                "Duration_sec": info.duration,
                "Sample_Rate": info.samplerate,
                "Channels": info.channels
            })

        except Exception as e:
            print("Error:", path, e)

df = pd.DataFrame(results)

print("\n========== DATASET SUMMARY ==========\n")

summary = df.groupby("Class").agg(
    WAV_Files=("File", "count"),
    Total_Duration_sec=("Duration_sec", "sum"),
    Average_Duration_sec=("Duration_sec", "mean")
).reset_index()

summary["Total_Duration_hours"] = summary["Total_Duration_sec"] / 3600

print(summary.to_string(index=False))

print("\n========== SAMPLE RATES ==========\n")
print(df["Sample_Rate"].value_counts())

print("\n========== TOTAL ==========\n")
print("Total WAV files:", len(df))
print("Total duration (hours):", round(df["Duration_sec"].sum() / 3600, 2))

# Save results
df.to_csv("coronahack_audio_details.csv", index=False)
summary.to_csv("coronahack_class_summary.csv", index=False)

print("\nSaved:")
print("coronahack_audio_details.csv")
print("coronahack_class_summary.csv")