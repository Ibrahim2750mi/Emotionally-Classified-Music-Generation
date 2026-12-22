"""Project locations. Every data, model and result path used by the code is defined here.

Override the three top-level roots with environment variables when the data or models live
elsewhere: ``EMOTION_DATA_DIR``, ``EMOTION_MODELS_DIR``, ``EMOTION_RESULTS_DIR``.

data/raw      original archives (DEAM audio + annotations, EMOPIA 2.2)            never modified
data/splits   authoritative manifests, frozen partitions, folds, test lock          never regenerated
data/cache    regenerable intermediates (mel windows, features, MERT, tokens)       safe to delete
models        selected model bundles, pretrained MusiCNN, tokenizer vocabulary
results       final evaluation records, selection evidence, verification reports
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = Path(os.environ.get("EMOTION_DATA_DIR", ROOT / "data"))
MODELS = Path(os.environ.get("EMOTION_MODELS_DIR", ROOT / "models"))
RESULTS = Path(os.environ.get("EMOTION_RESULTS_DIR", ROOT / "results"))

RAW = DATA / "raw"
SPLITS = DATA / "splits"
CACHE = DATA / "cache"

# Original archives
DEAM_AUDIO = RAW / "DEAM_audio.zip"
DEAM_ANNOTATIONS = RAW / "DEAM_Annotations.zip"
EMOPIA_ARCHIVE = RAW / "EMOPIA_2.2.zip"

# Authoritative manifests and partitions
DEAM_WINDOWS = SPLITS / "deam_windows.csv"          # 10 s windows, labels, original song-level split
DEAM_FOLDS = SPLITS / "deam_folds.csv"              # 5 song-grouped development folds
EMOPIA_CLIPS = SPLITS / "emopia_clips.csv"          # Module 1 EMOPIA manifest (split candidates)
EMOPIA_SPLITS = SPLITS / "emopia_splits.csv"        # locked train / validation / test clips
EMOPIA_SPLIT_MANIFEST = SPLITS / "emopia_split_manifest.json"
EMOPIA_TEST_LOCK = SPLITS / "emopia_test_lock.json"
PREPROCESSING_SUMMARY = SPLITS / "preprocessing_summary.json"

# Regenerable caches (built by the commands in docs/preprocessing.md)
PREPARED = CACHE / "prepared"                       # Module 1 output: mel.zip, notes.zip, manifests
MEL_ARCHIVE = PREPARED / "mel.zip"
AUDIO_FEATURES = CACHE / "audio_features"           # {split}.npz: musical (109) + MusiCNN (400)
ACOUSTIC = CACHE / "acoustic"                       # acoustic_{split}.npz: 200-D descriptors
MERT = CACHE / "mert"                               # development / test MERT window embeddings
MERT_DEVELOPMENT = MERT / "development" / "mert_v1_95m_windows.npz"
MERT_TEST = MERT / "test" / "mert_v1_95m_windows.npz"
MIDI = CACHE / "midi"                               # REMI tokens, augmentation cache, feature table
TRAINING = CACHE / "training"                       # resumable fold and checkpoint caches

# Selected models
AUDIO_CLASSIFIER = MODELS / "audio_emotion_classifier"
AUDIO_REGRESSOR = MODELS / "audio_valence_arousal_regressor"
MIDI_ENSEMBLE = MODELS / "midi_emotion_ensemble"
MIDI_TOKENIZER = MODELS / "midi_tokenizer"
MUSICNN = MODELS / "pretrained" / "msd-musicnn-1.onnx"
REGISTRY = CONFIGS / "models.yaml"

# Results
FINAL_EVALUATION = RESULTS / "final_evaluation"
DEAM_FINAL = FINAL_EVALUATION / "deam"
EMOPIA_FINAL = FINAL_EVALUATION / "emopia"
SELECTION = RESULTS / "model_selection"
VERIFICATION = RESULTS / "verification"
CROSS_DOMAIN = RESULTS / "cross_domain"
LOGS = CACHE / "logs"
