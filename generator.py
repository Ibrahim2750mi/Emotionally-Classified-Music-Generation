"""Mood-conditioned music with MusicGen, re-ranked by our emotion classifier."""
import librosa
import numpy as np
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from model import EmotionCNN
from preprocess import SR, log_mel

MODEL_ID = "facebook/musicgen-small"   # weights are CC-BY-NC 4.0
TOKENS_PER_SEC = 50


def build_prompt(valence, arousal, style="instrumental"):
    """Turn a point on the valence-arousal plane (-1..1) into a text prompt."""
    if arousal > 0.33:
        energy = "fast tempo, energetic, driving drums"
    elif arousal < -0.33:
        energy = "slow tempo, calm, soft and gentle"
    else:
        energy = "medium tempo, steady rhythm"
    if valence > 0.33:
        mood = "happy, uplifting, major key"
    elif valence < -0.33:
        mood = "sad, dark, minor key" if arousal <= 0.33 else "tense, angry, minor key"
    else:
        mood = "neutral, reflective mood"
    return f"{style} music, {mood}, {energy}"


class MoodGenerator:
    def __init__(self, classifier_path="emotion_cnn.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.musicgen = MusicgenForConditionalGeneration.from_pretrained(MODEL_ID).to(self.device)
        self.sample_rate = self.musicgen.config.audio_encoder.sampling_rate
        saved = torch.load(classifier_path, map_location="cpu")
        self.mean, self.std = saved["mean"], saved["std"]
        self.classifier = EmotionCNN()
        self.classifier.load_state_dict(saved["model"])
        self.classifier.eval()

    def score(self, audio):
        """Return the classifier's (valence, arousal) for one clip."""
        y = librosa.resample(audio, orig_sr=self.sample_rate, target_sr=SR)
        x = torch.from_numpy(log_mel(y)).float()
        with torch.no_grad():
            return self.classifier(((x - self.mean) / self.std)[None])[0].tolist()

    def generate(self, valence, arousal, seconds=8, candidates=3, style="instrumental"):
        """Generate several clips and order them by closeness to the target mood."""
        prompt = build_prompt(valence, arousal, style)
        inputs = self.processor(text=[prompt] * candidates, padding=True,
                                return_tensors="pt").to(self.device)
        out = self.musicgen.generate(**inputs, do_sample=True, guidance_scale=3,
                                     max_new_tokens=int(seconds * TOKENS_PER_SEC))
        clips = []
        for i in range(candidates):
            audio = out[i, 0].cpu().numpy().astype(np.float32)
            audio = audio / max(1.0, float(np.abs(audio).max()))   # avoid clipping
            v, a = self.score(audio)
            clips.append({"audio": audio, "valence": v, "arousal": a, "index": i,
                          "distance": float(np.hypot(v - valence, a - arousal))})
        return prompt, sorted(clips, key=lambda c: c["distance"])
