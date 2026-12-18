
from pathlib import Path
import pandas as pd

from config import AUDIO_DIR, METADATA_DIR

metadata_path = METADATA_DIR / "UrbanSound8K.csv"

print("Loading UrbanSound8K metadata...")
df = pd.read_csv(metadata_path)

print("Checking audio file paths...")

missing_files = []

for _, row in df.iterrows():
    audio_path = AUDIO_DIR / f"fold{row['fold']}" / row["slice_file_name"]

    if not audio_path.exists():
        missing_files.append(str(audio_path))

print("\n========== DATASET VALIDATION ==========")
print("Total metadata records:", len(df))
print("Missing audio files:", len(missing_files))

if missing_files:
    print("\nFirst missing files:")
    for file in missing_files[:10]:
        print(file)
else:
    print("\nSUCCESS: All metadata entries have matching audio files.")

print("\nSound classes:")
print(df["class"].value_counts())

print("\n========================================")

