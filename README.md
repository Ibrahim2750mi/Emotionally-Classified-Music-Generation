# Emotionally Classified Music Generation

## 1. Project Overview

Music is closely associated with human emotions. Different musical characteristics such as tempo, rhythm, pitch, melody, and instrumentation can contribute to the emotional experience of a listener.

The objective of this project is to explore the relationship between music and emotion and develop a system capable of generating short musical sequences based on emotional characteristics.

The project will investigate representing emotions using two dimensions:

- **Valence:** Represents the positivity or negativity of an emotional experience.
- **Arousal:** Represents the intensity or energy level of an emotional experience.

Using these dimensions, the system will explore how musical characteristics can be associated with different emotional states and how this information can guide music generation.

## 2. Objectives

- Understand the relationship between musical features and emotional characteristics.
- Explore audio datasets suitable for emotion-aware music generation.
- Process and analyse audio samples using digital signal processing techniques.
- Investigate methods for representing emotions using valence and arousal.
- Develop a music-generation approach that can incorporate emotional conditions.
- Evaluate generated audio samples based on their quality and emotional characteristics.

## 3. Proposed Approach

The project will be developed through the following stages:

### Stage 1: Dataset Exploration

- Identify and explore suitable music datasets.
- Understand the available audio samples and their annotations.
- Examine whether emotion labels or valence-arousal scores are available.
- Study the dataset distribution and identify preprocessing requirements.

### Stage 2: Audio Preprocessing and Feature Extraction

Explore audio-processing techniques such as:

- Audio loading and segmentation.
- Sampling rate conversion.
- Spectrogram generation.
- Short-Time Fourier Transform (STFT).
- Mel-frequency representations.
- Extraction of relevant audio features such as tempo, spectral characteristics, and rhythm.

### Stage 3: Emotion Representation

- Explore emotional representation using valence and arousal.
- Investigate how audio characteristics relate to these emotional dimensions.
- Study suitable approaches for obtaining or using emotion annotations.
- Explore how emotional information can be incorporated into the generation process.

### Stage 4: Music Generation

Investigate suitable deep-learning approaches for generating short musical sequences.

Potential approaches may include:

- Recurrent Neural Networks (RNNs) and LSTMs.
- Conditional Variational Autoencoders (CVAEs).
- Transformer-based architectures.
- Other suitable generative approaches depending on the dataset and project requirements.

The final architecture will be selected after dataset exploration and initial experimentation.

### Stage 5: Evaluation

Evaluate the generated samples using relevant measures, including:

- Audio quality and coherence.
- Musical consistency.
- Diversity of generated samples.
- Relationship between the intended emotional condition and the generated music.

Where feasible, subjective listening-based evaluation may also be considered.

## 4. Proposed Technical Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch or TensorFlow
- **Audio Processing:** Librosa, NumPy, SciPy
- **Data Analysis and Visualization:** Pandas, Matplotlib
- **Experimentation:** Jupyter Notebook

The final tools and libraries will depend on the selected dataset and architecture.

## 5. Expected Outcome

A working prototype that explores emotion-aware music generation and produces short musical samples based on selected emotional characteristics.

The project aims to combine audio signal processing, deep learning, and generative modelling to investigate how emotional information can influence music generation.

## 6. Future Scope

- Explore additional emotional categories and representations.
- Improve the coherence and diversity of generated music.
- Experiment with different generative architectures.
- Develop an interface for generating and listening to music samples.

## 7. Development Plan

The project will progress through dataset exploration, audio preprocessing, emotion representation, model development, experimentation, evaluation, and demonstration.

The methodology and model architecture will be refined as the project progresses.
