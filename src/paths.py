"""Portable locations for the Week 1 preprocessing snapshot."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CONFIGS=ROOT/"configs"
DATA=Path(os.environ.get("EMOTION_DATA_DIR",ROOT/"data"))
RAW=DATA/"raw"
SPLITS=DATA/"splits"
PREPARED=DATA/"cache/prepared"
DEAM_WINDOWS=SPLITS/"deam_windows.csv"
EMOPIA_CLIPS=SPLITS/"emopia_clips.csv"
