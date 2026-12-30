# Emotionally-Classified Music Generation

A system that learns how music relates to emotion, and uses that to generate short pieces of music for a requested mood. Emotion is described by two numbers: **arousal** (calm to energetic) and **valence** (sad to happy). The project has two models: one that predicts the mood of any audio clip, and one that generates new audio for a mood you choose.

**Author:** Rudra (IIT Roorkee, ECE)  
**Status:** The audio round trip works. I'm working on preprocessing the dataset.

[Decision log](decision_log.md) · [Timeline](timeline.md)

## Scope

### In scope

- A preprocessing pipeline that turns music into fixed-length log-mel spectrograms with arousal and valence labels
- An **emotion predictor**: a CNN that estimates continuous arousal and valence for a clip
- An **emotion-conditioned generator**: a Conditional VAE that creates spectrograms for a chosen arousal and valence
- Conversion of generated spectrograms to WAV audio
- A demo page for classifying uploaded audio and generating music from mood sliders
- An honest evaluation of both models, with sample audio in the repository

## Approach

The pipeline has four stages:

1. **Preprocess.** Songs from the DEAM dataset are resampled, cut into fixed-length clips, paired with their averaged arousal and valence labels, and converted to log-mel spectrograms.
2. **Predict emotion.** A CNN reads a spectrogram and predicts two numbers. It is compared against a simple "always predict the average" baseline.
3. **Generate.** A Conditional VAE learns to compress spectrograms into a small latent code and rebuild them, while being told each clip's arousal and valence. At generation time, I choose the mood, sample a random latent code, and decode a new spectrogram.
4. **Listen.** The generated spectrogram is converted to audio with Griffin-Lim, and the predictor from stage 2 checks whether the generated music actually carries the requested mood.

### Design decisions

1. **Check the round trip first.** I compared the original clips and the reconstructions by listening, measuring spectral errors and timing both decoders before choosing the settings.
2. **Labels are averaged per clip.** DEAM's annotations are dynamic ratings over time, and I average them over each clip's time span. The first 15 seconds of each song are excluded, since the annotations there are unstable.
3. **Splits are made by song, not by clip.** Clips from one song must never appear in both training and test data, or the scores would be inflated.
4. **Normalization uses training-set statistics only**, and is undone before converting generated spectrograms back to audio.
5. **Every model is compared against a baseline.** The predictor must beat the average-prediction baseline on MAE, RMSE, and correlation to count as having learned anything.
6. **Controllability is checked, not assumed.** I run the trained predictor on generated clips at different mood settings, and also listen to them myself.

## Proposed Tech Stack

*This is a proposal, not a final decision.*

| Layer | Choice | Reason |
| --- | --- | --- |
| Language | Python | The standard language for audio and machine-learning tools |
| Array work | NumPy and SciPy | Sparse mel filters, nonnegative least squares and batched FFTs for phase recovery |
| Audio | librosa | Loads recordings, computes the STFT and builds the mel filter bank |
| Data handling | pandas | DEAM's annotations are tables of ratings over time |
| Deep learning | PyTorch | Explicit training loops suit learning how models train, and it is flexible enough for both the CNN and the VAE |
| Training | Google Colab / Kaggle | My laptop has no usable GPU, so training runs on free cloud GPUs, with resumable checkpoints |
| Dataset | DEAM | Music with continuous arousal and valence ratings, which matches the regression target |
| Spectrogram to audio | Griffin–Lim | I implemented the phase recovery loop with NumPy and SciPy to process FFTs in batches and reduce CPU time |
| Demo | Gradio | A quick way to build an upload-and-sliders page |
| Fallback generator | LSTM on MIDI (EMOPIA dataset) | Easier to make sound clean if spectrogram generation turns out not to work |

## Roadmap (4 Weeks)

### Week 1: Fundamentals (done)

Python, NumPy, and librosa basics.

### Week 2: Audio DSP and preprocessing (done)

- Studied audio DSP: sampling, the Fourier transform, the STFT, spectrograms, and the mel scale (Valerio Velardo's audio series)
- Built the audio-to-log-mel and mel-to-audio functions, and used a Griffin-Lim round trip to choose the spectrogram settings
- Split DEAM by song, averaged arousal and valence labels for each five-second clip, and cached the log-mel spectrograms

### Week 3: Emotion prediction and generative-model foundations

- Learn neural network fundamentals (backpropagation, training loops) and the PyTorch workflow
- Set up Colab or Kaggle GPU training with checkpoints
- Build the baseline and the CNN emotion predictor, then evaluate with MAE, RMSE, and correlation
- Implement inference for 5-15 second clips by averaging predictions over windows
- Learn VAEs (the KL term, reparameterization, conditioning), and build a VAE and a Conditional VAE on MNIST as a sanity check

**Milestone:** the predictor beats the baseline on unseen songs, and a working Conditional VAE exists on MNIST.

### Week 4: Generation, evaluation, and delivery

- Design the convolutional Conditional VAE for mel spectrograms, and run an overfitting test on a small subset before full training
- Train on Colab or Kaggle, use KL annealing against posterior collapse, and generate clips for different moods
- **Decision gate:** if the generated clips are not recognizable as music, switch to emotion-conditioned MIDI generation (LSTM on EMOPIA) with a reduced scope, keeping the DEAM predictor
- Evaluate controllability with the predictor and listening comparisons
- Build the Gradio demo: upload a clip to read its mood, and move the sliders to generate, play, and export music
- Write the final README with reproducible instructions, results, limitations, and sample audio, and record a 2-minute demo video

**Milestone:** a trained predictor and a working generator with an honest evaluation, and a demo anyone can run.

## Risks and Open Questions

- **Audio quality.** Griffin-Lim output can sound metallic, and a CVAE trained on spectrograms tends to give blurry results. The mood control may show up as loudness and density, not as recognizable melody. The decision gate and the MIDI fallback exist for this.
- **Dataset size.** DEAM has a limited number of usable clips per song, so I will use overlapping windows for training data (while keeping the split by song).
- **Compute limits.** Free Colab and Kaggle sessions have time limits, so training must save checkpoints and resume.

## Deliverables

- [ ] Preprocessing pipeline with arousal and valence labels
- [ ] CNN emotion predictor, evaluated against a baseline
- [ ] Emotion-conditioned generator that produces audio clips
- [ ] Demo page (classification and generation)
- [ ] GitHub repository with README and sample audio
- [ ] 2-minute demo video
