
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "UrbanSound8K"
AUDIO_DIR = DATASET_DIR / "audio"
METADATA_DIR = DATASET_DIR / "metadata"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Audio configuration
SAMPLE_RATE = 22050
DURATION = 4
NUM_SAMPLES = SAMPLE_RATE * DURATION

# Mel spectrogram configuration
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
FMIN = 0
FMAX = 11025

# Dataset configuration
NUM_CLASSES = 10

CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]

# Training configuration
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42

# Dataset split
TRAIN_FOLDS = list(range(1, 9))
VALIDATION_FOLDS = [9]
TEST_FOLDS = [10]

# Device configuration
DEVICE = "cpu"
