
from pathlib import Path
import numpy as np

from preprocessing.audio_processor import preprocess_audio
from preprocessing.feature_extractor import extract_features

# Select an actual UrbanSound8K audio file
audio_dir = Path("data/UrbanSound8K/audio")
audio_file = next(audio_dir.glob("fold1/*.wav"))

print("Testing file:", audio_file.name)

# Step 1: Preprocess audio
audio = preprocess_audio(audio_file)

print("\nAudio preprocessing:")
print("Shape:", audio.shape)
print("Data type:", audio.dtype)
print("Duration:", len(audio) / 22050, "seconds")

# Step 2: Extract Mel spectrogram features
features = extract_features(audio)

print("\nFeature extraction:")
print("Shape:", features.shape)
print("Data type:", features.dtype)
print("All values finite:", np.isfinite(features).all())

# Step 3: Basic validation
assert audio.shape == (88200,)
assert features.shape == (1, 128, 173)
assert features.dtype == np.float32
assert np.isfinite(features).all()

print("\nSUCCESS: Real audio preprocessing and feature extraction work!")

