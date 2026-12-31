# Emotionally Classified Music Generation

## Project Overview
This project explores AI-based music generation guided by emotional dimensions: **Valence** (positive or negative mood) and **Arousal** (calm or energetic mood).

The objective is to generate short music clips corresponding to selected emotional characteristics.

## Proposed Methodology

1. **Data Collection:** Use the DEAM dataset containing music audio and valence-arousal annotations.
2. **Audio Preprocessing:** Process audio clips and extract Mel spectrogram features.
3. **Emotion Prediction:** Train a Convolutional Neural Network (CNN) to predict valence and arousal values from audio features.
4. **Music Generation:** Use a pretrained MusicGen model with emotion-related text prompts derived from valence and arousal values.
5. **User Interface:** Provide an interface to select emotional values and generate music clips.

## Technologies
- Python
- PyTorch
- Librosa
- NumPy
- Hugging Face Transformers
- Meta MusicGen
- Gradio

## Expected Outcome
A system that connects emotion analysis with AI-based music generation and produces short music samples guided by emotional preferences.

## Project Status
The methodology and implementation may be refined as the project progresses.
