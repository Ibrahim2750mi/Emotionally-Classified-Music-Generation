# Preprocessing contract

The runnable implementation is in `src/preprocessing/`; configuration is in `configs/preprocessing.yaml`.

1. Decode with SoundFile as float32, reject empty/non-finite signals, average channels, resample to 16 kHz with SciPy polyphase filtering. Preserve amplitude; do not peak-normalise or trim silence.
2. Read the archive's averaged-per-song valence and arousal tables. Preserve their explicit millisecond timestamps and require labels in [-1, 1].
3. Start non-overlapping 10-second windows at the first paired timestamp. Require a complete waveform and all 20 paired ratings. Exclude effectively silent windows.
4. Apply a Hann-window STFT without centre padding; normalise power by the squared window sum. Apply 64 HTK triangular Mel filters and 10 log10 power with floor 1e-10.
5. Store stable `song_start.npy` keys and mean valence/arousal; assign deterministic song partitions using seed 42. Quadrants use sign (zero positive).
6. Parse EMOPIA notes and verify filenames against authoritative label.csv quadrant annotations.

Run `python -m src.preprocessing.prepare_dataset --help` for paths. Preparation requires fresh output and stages its files before final rename. The complete archive set is required. Optional comparisons against local authoritative manifests run only when those files exist.

The exploration script is a notebook alternative runnable from the repository root. It reads training rows only, keeps one duration per recording, and records deterministic example selection in JSON. No raw audio is included in this repository.

Annotation timestamps are used as supplied. An apparent perceptual lag would require independent investigation; no automatic correction is claimed.
