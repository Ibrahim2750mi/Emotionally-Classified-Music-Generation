import math
import time
from pathlib import Path
from threading import Lock

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .prompts import build_prompt


MODEL_ID = "facebook/musicgen-medium"
DEFAULT_SEEDS = (42, 123, 256)
_GENERATION_LOCK = Lock()


def postprocess_audio(audio, sr, fade_in_duration=0.05, fade_out_duration=0.25, peak_limit=0.98):
    audio = np.asarray(audio, dtype=np.float32).copy()

    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected a nonempty, finite mono waveform.")
    if sr <= 0 or min(fade_in_duration, fade_out_duration) < 0 or not 0 < peak_limit <= 1:
        raise ValueError("Invalid sampling rate, fade duration or peak limit.")

    fade_in = min(int(sr * fade_in_duration), len(audio) // 2)
    fade_out = min(int(sr * fade_out_duration), len(audio) // 2)

    if fade_in:
        audio[:fade_in] *= np.linspace(0, 1, fade_in)
    if fade_out:
        audio[-fade_out:] *= np.linspace(1, 0, fade_out)

    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        raise ValueError("Generated audio is silent.")
    if peak > peak_limit:
        audio *= peak_limit / peak

    return audio


def extract_audio_features(audio, sr):
    tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
    rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
    spectrum = np.abs(librosa.stft(audio))

    return {
        "estimated_tempo": round(float(np.asarray(tempo).item()), 3),
        "rms_db": round(float(20 * np.log10(max(rms, 1e-10))), 3),
        "spectral_centroid": round(float(librosa.feature.spectral_centroid(S=spectrum, sr=sr).mean()), 3),
        "spectral_bandwidth": round(float(librosa.feature.spectral_bandwidth(S=spectrum, sr=sr).mean()), 3),
        "zero_crossing_rate": round(float(librosa.feature.zero_crossing_rate(audio).mean()), 6),
        "spectral_rolloff": round(float(librosa.feature.spectral_rolloff(S=spectrum, sr=sr).mean()), 3),
    }


class MusicGenGenerator:
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = None
        self.model = None
        self.sample_rate = None
        self.frame_rate = None
        self.num_codebooks = None

    def _load_model(self):
        if self.model is not None:
            return

        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = MusicgenForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        ).to(self.device).eval()

        encoder = model.config.audio_encoder
        self.sample_rate = encoder.sampling_rate
        self.frame_rate = self.sample_rate / math.prod(encoder.upsampling_ratios)
        self.num_codebooks = model.config.decoder.num_codebooks
        self.processor = processor
        self.model = model

    @torch.inference_mode()
    def generate_music(
        self,
        prompt,
        duration=10,
        seed=42,
        guidance_scale=3.0,
        temperature=1.0,
        top_k=250,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Provide a nonempty music prompt.")
        if not 5 <= duration <= 15:
            raise ValueError("Duration must be between 5 and 15 seconds.")
        if not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an integer between 0 and 4294967295.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite.")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("Guidance scale must be nonnegative and finite.")
        if not isinstance(top_k, int) or top_k < 0:
            raise ValueError("Top-k must be a nonnegative integer.")

        with _GENERATION_LOCK:
            self._load_model()
            inputs = self.processor(text=[prompt], padding=True, return_tensors="pt").to(self.device)
            token_count = math.ceil(duration * self.frame_rate) + self.num_codebooks
            sample_count = round(duration * self.sample_rate)
            devices = []
            if self.device.type == "cuda":
                index = self.device.index
                devices.append(torch.cuda.current_device() if index is None else index)

            with torch.random.fork_rng(devices=devices):
                torch.default_generator.manual_seed(seed)
                if devices:
                    with torch.cuda.device(devices[0]):
                        torch.cuda.manual_seed(seed)
                        torch.cuda.synchronize(self.device)
                        torch.cuda.reset_peak_memory_stats(self.device)

                start = time.perf_counter()
                generated = self.model.generate(
                    **inputs,
                    do_sample=True,
                    guidance_scale=guidance_scale,
                    temperature=temperature,
                    top_k=top_k,
                    max_new_tokens=token_count,
                )
                audio = generated[0, 0, :sample_count].float().cpu().numpy().copy()
                elapsed = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated(self.device) / 1024**3 if devices else 0.0

        if len(audio) != sample_count or not np.isfinite(audio).all():
            raise RuntimeError("MusicGen returned an incomplete or invalid waveform.")

        return audio, {
            "model": MODEL_ID,
            "prompt": prompt,
            "seed": seed,
            "duration": duration,
            "sampling_rate": self.sample_rate,
            "guidance_scale": guidance_scale,
            "temperature": temperature,
            "top_k": top_k,
            "generation_time": round(elapsed, 3),
            "peak_gpu_memory_gb": round(peak, 3),
        }

    def generate_emotional_music(
        self,
        arousal,
        valence,
        genre="electronic",
        duration=10,
        seed=42,
        guidance_scale=3.0,
        temperature=1.0,
        top_k=250,
    ):
        config = build_prompt(arousal, valence, genre)
        audio, metadata = self.generate_music(
            prompt=config["prompt"],
            duration=duration,
            seed=seed,
            guidance_scale=guidance_scale,
            temperature=temperature,
            top_k=top_k,
        )
        audio = postprocess_audio(audio, self.sample_rate)
        return audio, {
            **metadata,
            "genre": config["genre"],
            "target_arousal": arousal,
            "target_valence": valence,
            "target_mood": config["mood"],
            "requested_tempo": config["tempo"],
            **extract_audio_features(audio, self.sample_rate),
        }

    def generate_candidates(
        self,
        emotion,
        arousal,
        valence,
        output_dir,
        genre="electronic",
        duration=10,
        seeds=DEFAULT_SEEDS,
        guidance_scale=3.0,
        temperature=1.0,
        top_k=250,
    ):
        emotion = emotion.strip().lower()
        if not emotion or not emotion.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Use letters, digits, hyphens or underscores for the emotion name.")

        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Provide at least one seed and no duplicates.")
        if any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("Seeds must be integers between 0 and 4294967295.")

        output_dir = Path(output_dir)
        paths = [output_dir / f"{emotion}_seed{seed}.wav" for seed in seeds]
        for path in paths:
            if path.exists():
                raise FileExistsError(f"Candidate already exists. Choose another output directory: {path}")

        output_dir.mkdir(parents=True, exist_ok=True)
        records = []

        for seed, path in zip(seeds, paths):
            audio, metadata = self.generate_emotional_music(
                arousal=arousal,
                valence=valence,
                genre=genre,
                duration=duration,
                seed=seed,
                guidance_scale=guidance_scale,
                temperature=temperature,
                top_k=top_k,
            )
            with path.open("xb") as output:
                sf.write(output, audio, self.sample_rate, format="WAV", subtype="PCM_16")

            records.append({"emotion": emotion, "filename": path.name, **metadata})

        return pd.DataFrame(records)
