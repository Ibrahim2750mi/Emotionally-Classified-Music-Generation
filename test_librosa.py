import librosa
import numpy as np
import soundfile as sf

# 1. Audio Load Karna
print("--- Step 1: Loading Audio ---")
y, sr = librosa.load("song.mp3", sr=22050, duration=5.0)
print("Sample rate (sr):", sr)
print("Waveform shape:", y.shape)
print("First 5 values:", y[:5])

# 2. Fixed Length Banana (Padding/Trimming)
print("\n--- Step 2: Fixing Length ---")
target_len = 22050 * 5  # 5 seconds = 110,250 numbers
if len(y) < target_len:
    y = np.pad(y, (0, target_len - len(y)))
else:
    y = y[:target_len]
print("Fixed waveform shape:", y.shape)

# 3. Mel-Spectrogram Banana
print("\n--- Step 3: Creating Mel-Spectrogram ---")
mel_spec = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=2048,
    hop_length=512,
    n_mels=128
)
print("Mel-spectrogram shape:", mel_spec.shape)
print("Min value:", mel_spec.min(), "| Max value:", mel_spec.max())

# 4. Log-Mel Spectrogram (dB scale) Banana
print("\n--- Step 4: Converting to Log-Mel (dB) ---")
log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
print("Log-Mel Min (dB):", log_mel_spec.min(), "| Max (dB):", log_mel_spec.max())

# 5. Normalisation (Neural Network ke liye 0 se 1 ke beech laana)
print("\n--- Step 5: Normalising (0 to 1) ---")
norm_spec = (log_mel_spec + 80.0) / 80.0
norm_spec = np.clip(norm_spec, 0.0, 1.0)
print("Normalised Min:", norm_spec.min(), "| Max:", norm_spec.max())

# 6. Spectrogram Se Wapas Audio Banana (Griffin-Lim)
print("\n--- Step 6: Synthesizing back to Audio ---")
# Pehle normalisation ulta karo (0..1 se wapas -80..0 dB)
denorm_log_mel = (norm_spec * 80.0) - 80.0
# dB se wapas power scale
mel_power_back = librosa.db_to_power(denorm_log_mel)
# Griffin-Lim se audio waveform banao
audio_reconstructed = librosa.feature.inverse.mel_to_audio(
    mel_power_back,
    sr=sr,
    n_fft=2048,
    hop_length=512,
    n_iter=32
)
sf.write("output_test.wav", audio_reconstructed, sr)
print("Saved 'output_test.wav'! Ise play karke suniye.")