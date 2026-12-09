# Emotionally Classified Music Generation (Tinkering Lab IITR Winter Projects 2026)

## Goal
Predict the emotion (arousal + valence) of a music clip from its spectrogram, then generate new short music clips conditioned on a target mood.

- Track: Software (AI/ML), 4 weeks
- Stack: Python, librosa, PyTorch, Google Colab (free GPU), Gradio/Streamlit
- Dataset: DEAM (MediaEval Emotion in Music) or EmoMusic

## 4-Week Roadmap

**Week 1: Audio DSP & dataset (learn)**
- Learn sampling, STFT, Mel-spectrograms with librosa
- Explore the emotion dataset; compare high-arousal vs calm spectrograms
- Milestone: script that converts audio clips to spectrograms paired with arousal/valence labels

**Week 2: Emotion model baseline (core MVP)**
- Train a CNN (or CNN + LSTM) on spectrograms in Colab to predict arousal and valence
- Milestone: scores any 5-15 s clip on arousal & valence

**Week 3: Generative model (tinker twist)**
- Conditional VAE or LSTM/Transformer conditioned on emotion labels
- Generate 5-15 s clips (MIDI or spectrogram to audio) for a target mood
- Milestone: clips generated for e.g. High Arousal + High Valence

**Week 4: Synthesis, demo, video**
- Convert outputs to `.wav` (Griffin-Lim / vocoder / MIDI synth), wrap in Gradio/Streamlit
- Push to GitHub with sample clips, 2-minute demo video

## Deliverables
- [ ] Spectrogram + arousal/valence preprocessing pipeline
- [ ] Emotion-conditioned music generation model (5-15 s clips)
- [ ] GitHub repo with sample generated audio + 2-minute demo video

## My ML learning plan (10 days)
- Day 1: quick check, 2-layer net in NumPy with hand-computed gradients (I already know the backprop concept)
- Day 2-3: PyTorch basics (60-Minute Blitz): tensors, autograd, nn.Module, DataLoader, training loop
- Day 4: FashionMNIST classifier in PyTorch (Mac GPU via MPS is fine for small tests)
- Day 5: CNN on FashionMNIST + librosa script (wav to mel-spectrogram)
- Day 6: download DEAM, build log-mel + label pairs, random-forest-on-MFCC baseline
- Day 7-8: train the spectrogram CNN on Colab (MSE, 2 outputs), beat the baseline
- Day 9: autoencoder then VAE on MNIST first, plot latent space
- Day 10: conditional VAE on MNIST (condition on digit), then move to music

