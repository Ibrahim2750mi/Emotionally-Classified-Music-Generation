import glob, os
import numpy as np, pretty_midi, librosa

# Q1, Q2, Q3, Q4
EMOTIONS = ["happy", "angry", "sad", "calm"]
SR = 22050

def list_clips(midi_dir):
    paths = sorted(glob.glob(os.path.join(midi_dir, "*.mid")))
    if not paths:
        raise SystemExit(f"No .mid files found in {midi_dir}")
    names = [os.path.basename(p)[:-4] for p in paths]
    labels = np.array([int(n[1]) - 1 for n in names])
    songs = np.array([n[3:].rsplit("_", 1)[0] for n in names])
    return paths, labels, songs

def audio_features(midi_path):
    y = pretty_midi.PrettyMIDI(midi_path).synthesize(fs=SR)[: SR * 30]
    y = np.pad(y, (0, max(0, SR - len(y)))).astype(np.float32)
    feats = [librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20),
             librosa.feature.chroma_stft(y=y, sr=SR),
             librosa.feature.spectral_centroid(y=y, sr=SR),
             librosa.feature.rms(y=y),
             librosa.feature.zero_crossing_rate(y)]
    stats = [s for f in feats for s in (f.mean(axis=1), f.std(axis=1))]
    tempo = librosa.feature.tempo(y=y, sr=SR)
    return np.concatenate(stats + [tempo])
