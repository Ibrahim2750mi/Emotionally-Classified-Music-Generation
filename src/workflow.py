"""One entry point for preparing data, training the selected models, audits and tests.

  python -m src.workflow status                    # models, caches, frozen partitions, final results
  python -m src.workflow rebuild-caches            # all regenerable CPU caches, in dependency order
  python -m src.workflow <action> [--force]

Run ``python -m src.workflow --help`` for the action list. GPU actions (MERT extraction, BiGRU
refits) run in the CUDA environment named by EMOTION_GPU_PYTHON (default: current Python).
The two one-time test evaluations have been completed; their actions stay guarded and refuse to run
again (results/final_evaluation/*/results.json are the completion markers).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from src.paths import (ACOUSTIC, AUDIO_CLASSIFIER, AUDIO_FEATURES, AUDIO_REGRESSOR, DEAM_FINAL, DEAM_FOLDS, EMOPIA_FINAL,
                       EMOPIA_TEST_LOCK, MEL_ARCHIVE, MERT_DEVELOPMENT, MIDI, MIDI_ENSEMBLE, MIDI_TOKENIZER, MUSICNN,
                       PREPARED, ROOT)

CONFIRM = "I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET"



def _gpu_python():
    """CUDA environment for MERT and BiGRU (EMOTION_GPU_PYTHON, else this Python)."""
    path = os.environ.get("EMOTION_GPU_PYTHON")
    return path or sys.executable


def _py(*args, gpu=False):
    """Run a module in a child process with live output; raise on failure."""
    cmd = [_gpu_python() if gpu else sys.executable, *args]
    print(f"[Workflow] $ {' '.join(cmd)}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    code = subprocess.call(cmd, cwd=ROOT, env=env)
    if code:
        raise SystemExit(f"Step failed with exit code {code}: {' '.join(args)}")


# -------------------------------------------------------------- status
def a_status(a):
    groups = {
        "Selected models": {
            "audio_emotion_classifier": AUDIO_CLASSIFIER / "config.json",
            "audio_valence_arousal_regressor": AUDIO_REGRESSOR / "config.json",
            "midi_emotion_ensemble": MIDI_ENSEMBLE / "config.json",
            "midi_tokenizer": MIDI_TOKENIZER / "tokenizer_config.json",
            "MusiCNN weights": MUSICNN,
        },
        "Frozen partitions": {"DEAM development folds": DEAM_FOLDS, "EMOPIA test lock": EMOPIA_TEST_LOCK},
        "One-time test evaluations (completed = locked)": {
            "DEAM (audio)": DEAM_FINAL / "results.json", "EMOPIA (MIDI)": EMOPIA_FINAL / "results.json"},
        "Regenerable caches (needed only for training/audits)": {
            "Module 1 mel windows": MEL_ARCHIVE, "audio features": AUDIO_FEATURES / "train.npz",
            "acoustic descriptors": ACOUSTIC / "acoustic_train.npz", "MERT development": MERT_DEVELOPMENT,
            "MIDI tokens": next(iter(sorted(MIDI.glob("tokens_*.npz"))), MIDI / "tokens_*.npz"),
            "MIDI features": MIDI / "symbolic_features.csv"},
    }
    for title, items in groups.items():
        print(f"\n== {title}")
        for label, path in items.items():
            print(f"   {'present' if Path(path).exists() else 'missing':<8} {label}")


def a_test(a):
    _py("-m", "pytest", "-q", "tests")


# ------------------------------------------------------- preprocessing
def a_prepare_data(a):
    """Module 1: raw archives -> data/cache/prepared (mel.zip, notes.zip, manifests checked against data/splits)."""
    print("[Workflow] Module 1 preprocessing: ~15-25 min CPU for DEAM audio decoding.")
    _py("-m", "src.preprocessing.prepare_dataset")


def a_audio_features(a):
    """109-D musical + 400-D MusiCNN features of every DEAM window (resumable)."""
    _py("-m", "src.audio.features")


def a_acoustic_cache(a):
    for split in ("train", "validation"):
        _py("-m", "src.audio.acoustic_cache", "build", "--split", split, *(["--force"] if a.force else []))


def a_acoustic_verify(a):
    _py("-m", "src.audio.acoustic_cache", "verify", "--audio", "3")


def a_emopia_split(a):
    """Verify the locked EMOPIA partition (never re-draws it)."""
    from src.symbolic import splits
    splits.load_splits()
    print("[Workflow] EMOPIA split matches its lock")


def a_emopia_audit(a):
    from src.symbolic import pipeline
    pipeline.prepare(print, force=a.force)


def a_tokenize(a):
    from src.symbolic import pipeline
    pipeline.tokenize(print, force=a.force)


def a_midi_features(a):
    _py("-m", "src.symbolic.training", "features", *(["--force"] if a.force else []))


def a_rebuild_caches(a):
    """Every regenerable CPU cache in dependency order; existing outputs are reused."""
    t0 = time.time()
    steps = [("prepare-data", PREPARED, a_prepare_data), ("audio-features", AUDIO_FEATURES / "test.npz", a_audio_features),
             ("acoustic-cache", ACOUSTIC / "acoustic_validation.npz", a_acoustic_cache),
             ("tokenize", None, a_tokenize), ("midi-features", MIDI / "symbolic_features.csv", a_midi_features)]
    for i, (name, output, fn) in enumerate(steps, 1):
        if output is not None and output.exists() and not a.force:
            print(f"[Workflow] [{i}/{len(steps)}] {name}: exists, skipped ({output})", flush=True)
            continue
        print(f"[Workflow] [{i}/{len(steps)}] {name} | Elapsed={(time.time() - t0) / 60:.1f} min", flush=True)
        fn(a)
    print(f"[Workflow] rebuild-caches completed in {(time.time() - t0) / 60:.1f} min. "
          "MERT embeddings are GPU work: python -m src.workflow mert-extract")


# ----------------------------------------------------------------- MERT
def _mert_args(a):
    return ["--batch-size", str(a.batch_size), "--device", a.device, *(["--allow-download"] if a.allow_download else [])]


def a_mert_manifest(a):
    _py("-m", "src.audio.mert_features", "export-manifest")


def a_mert_extract(a):
    print("[Workflow] MERT extraction: 5805 windows, ~10 min on an RTX 3050 (fp16), ~4 h on CPU; resumable.")
    _py("-m", "src.audio.mert_features", "extract", *_mert_args(a), gpu=True)


def a_mert_validate(a):
    _py("-m", "src.audio.mert_features", "validate", "--cache", str(MERT_DEVELOPMENT))


# ------------------------------------------------------------- training
def a_train_audio_classifier(a):
    """Refit the audio emotion classifier recipe into data/cache/training (the deployed bundle is not touched)."""
    _py("-m", "src.audio.classifier_training")


def a_train_audio_regressor(a):
    _py("-m", "src.audio.regressor_training")


def a_train_midi_ensemble(a):
    print("[Workflow] Feature classifier + 3 BiGRU refits: ~10 min on the RTX 3050.")
    _py("-m", "src.symbolic.ensemble_training", gpu=True)


def a_classifier_selection(a):
    """Reproduce the Module 2.2 nested-CV classifier comparison (~1-2 h CPU) into data/cache/training."""
    _py("-m", "src.audio.classifier_selection", "optimise")


# ----------------------------------------------------- audits / reports
def a_leakage(a):
    from src.audio import leakage
    from src.symbolic import leakage as sym
    leakage.run()
    sym.run()


def a_reconcile(a):
    _py("-m", "src.symbolic.reconcile")


def a_cross_domain(a):
    """Audio classifier on all 159 rendered EMOPIA validation clips (~40-60 min CPU)."""
    _py("-m", "src.symbolic.cross_domain", *(["--summarise"] if a.summarise else []))


def a_verify_inference(a):
    _py("-m", "src.verify_inference")


# ------------------------------------------------- one-time evaluations
def a_final_test_audio(a):
    """Guarded one-time DEAM historical test (completed; refuses to run again)."""
    from src.audio.final_evaluation import check_guards
    check_guards(a.confirm)
    _py("-m", "src.audio.final_evaluation", "--confirm", a.confirm)


def a_final_test_symbolic(a):
    """Guarded one-time EMOPIA test (completed; refuses to run again)."""
    from src.symbolic.final_evaluation import check_guards
    check_guards(a.confirm)
    _py("-m", "src.symbolic.final_evaluation", "--confirm", a.confirm)


ACTIONS = {name[2:].replace("_", "-"): fn for name, fn in globals().items() if name.startswith("a_")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=sorted(ACTIONS))
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--confirm", default="")
    p.add_argument("--summarise", action="store_true")
    a = p.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    ACTIONS[a.action](a)


if __name__ == "__main__":
    main()
