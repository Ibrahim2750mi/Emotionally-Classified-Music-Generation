import argparse
import librosa
import numpy as np
import torch

from src.config import (
    SR,
    CLIP_DURATION,
    STATS_PATH,
    FINAL_MODEL_PATH
)

from src.models.cnn_bilstm import MusicEmotionCRNN
from src.preprocessing import generate_spectrogram


class EmotionPredictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load trained CNN
        self.model = MusicEmotionCRNN().to(self.device)

        self.model.load_state_dict(
            torch.load(
                FINAL_MODEL_PATH,
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.eval()

        # Load training normalization statistics
        with np.load(STATS_PATH) as stats:

            self.mean = float(stats["mean"])
            self.std = float(stats["std"])

    @staticmethod
    def get_mood(arousal, valence):

        threshold = 0.10

        if (
            abs(arousal) < threshold
            and abs(valence) < threshold
        ):
            return "Neutral"

        if abs(valence) < threshold:

            if arousal > 0:
                return "Energetic"

            return "Low Energy"

        if abs(arousal) < threshold:

            if valence > 0:
                return "Pleasant"

            return "Unpleasant"

        if arousal > 0 and valence > 0:
            return "Happy / Excited"

        if arousal > 0 and valence < 0:
            return "Angry / Tense"

        if arousal < 0 and valence > 0:
            return "Calm / Relaxed"

        return "Sad / Melancholic"

    @torch.inference_mode()
    def predict_clip(self, audio):

        # Generate Mel-spectrogram
        spectrogram = generate_spectrogram(audio)

        # Normalize
        spectrogram = (
            spectrogram - self.mean
        ) / self.std

        # Convert to input tensor
        tensor = torch.from_numpy(
            spectrogram
        ).float()

        tensor = tensor.unsqueeze(0).unsqueeze(0)

        tensor = tensor.to(self.device)

        # Predict emotions
        prediction = self.model(tensor)

        return prediction[0].cpu().numpy()

    def predict(self, audio_path):

        audio, _ = librosa.load(
            audio_path,
            sr=SR,
            mono=True
        )

        duration = len(audio) / SR

        if not 5 <= duration <= 15:
            raise ValueError(
                "Audio must be between 5 and 15 seconds."
            )

        if (
            not np.isfinite(audio).all()
            or np.max(np.abs(audio)) < 1e-6
        ):
            raise ValueError("Silent or invalid audio.")

        clip_length = SR * CLIP_DURATION

        if len(audio) <= clip_length:

            predictions = [
                self.predict_clip(audio)
            ]

        else:

            predictions = [
                self.predict_clip(audio[:clip_length]),
                self.predict_clip(audio[-clip_length:])
            ]

        arousal, valence = np.mean(
            predictions,
            axis=0
        )

        return {
            "duration": round(duration, 2),
            "arousal": float(arousal),
            "valence": float(valence),
            "mood": self.get_mood(arousal, valence)
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        type=str,
        required=True
    )

    args = parser.parse_args()

    predictor = EmotionPredictor()

    result = predictor.predict(args.audio)

    print("\nMusic Emotion Prediction")
    print("-" * 30)

    print(f"Duration: {result['duration']} seconds")
    print(f"Arousal: {result['arousal']:.4f}")
    print(f"Valence: {result['valence']:.4f}")
    print(f"Mood: {result['mood']}")