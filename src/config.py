import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

PRIVATE_ROOT = Path(os.environ["PRIVATE_ROOT"])

# Dataset paths
DATASET_PATH = PRIVATE_ROOT / "Datasets" / "Deam"

AUDIO_PATH = DATASET_PATH / "MEMD_audio"

ANNOTATIONS_PATH = (
    DATASET_PATH
    / "annotations"
    / "annotations averaged per song"
    / "dynamic (per second annotations)"
)

# Output paths
PROCESSED_PATH = PRIVATE_ROOT / "processed"
SPECTROGRAM_PATH = PROCESSED_PATH / "spectrograms"
LABELS_PATH = PROCESSED_PATH / "labels.csv"

# Audio parameters
SR = 22050
CLIP_DURATION = 10
STEP_SIZE = 5
START_TIME = 15
ANNOTATION_RATE = 2

# Spectrogram parameters
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

RANDOM_SEED = 42

# Week 2 - Training configuration

BATCH_SIZE = 16
NUM_WORKERS = 0

STATS_PATH = PROCESSED_PATH / "normalization_stats.npz"

# Training hyperparameters

EPOCHS = 30
LEARNING_RATE = 0.001

EARLY_STOPPING_PATIENCE = 5

LR_PATIENCE = 2
LR_FACTOR = 0.5


# Model checkpoints and results

CHECKPOINT_DIR = PRIVATE_ROOT / "checkpoints" / "custom_cnn"

RESULTS_DIR = PRIVATE_ROOT / "results" / "custom_cnn"

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"

LATEST_MODEL_PATH = CHECKPOINT_DIR / "latest_model.pth"

HISTORY_PATH = RESULTS_DIR / "history.csv"


# Final selected emotion regression model

FINAL_MODEL_PATH = (
    PRIVATE_ROOT
    / "checkpoints"
    / "experiments"
    / "bilstm_balanced"
    / "best_model.pth"
)