## Week 1 - Audio Signal Processing and Dataset Preparation

### Objective

Develop a preprocessing pipeline that converts music recordings
into Log-Mel spectrograms paired with continuous arousal and
valence emotion labels.

### Dataset

This project uses the DEAM dataset containing 1,802 music
recordings with continuous emotion annotations.

Official dataset:
https://cvml.unige.ch/databases/DEAM/

### Topics Covered

- Digital audio fundamentals
- Waveform analysis
- Audio resampling
- Fast Fourier Transform (FFT)
- Short-Time Fourier Transform (STFT)
- Mel filter banks
- Log-Mel spectrograms
- Audio segmentation
- Emotion annotation alignment
- Dataset validation

### Preprocessing Configuration

| Parameter | Value |
|---|---|
| Sampling rate | 22050 Hz |
| Clip duration | 10 seconds |
| Step size | 5 seconds |
| Overlap | 50% |
| FFT size | 2048 |
| Hop length | 512 |
| Mel bands | 128 |
| Spectrogram dimensions | 128 x 431 |
| Annotation sampling rate | 2 Hz |

### Dataset Statistics

| Metric | Value |
|---|---:|
| Original recordings | 1802 |
| Generated clips | 11162 |
| Training clips | 8661 |
| Validation clips | 1157 |
| Testing clips | 1344 |
| Missing values in labels | 0 |
| Duplicate filenames | 0 |
| Recordings shared across splits | 0 |
| Arousal-valence correlation | 0.400 |

### Installation

Create and activate a Python virtual environment.

Install the required dependencies:

    python -m pip install -r requirements.txt

### Configuration

Download and extract the DEAM audio and annotation archives
from the official dataset website.

Create a .env file using .env.example as a template and
configure PRIVATE_ROOT to point to your local storage directory.

Expected dataset directory structure:

    PRIVATE_ROOT/
        Datasets/
            Deam/
                MEMD_audio/
                annotations/
                    annotations averaged per song/
                        dynamic (per second annotations)/
                metadata/

### Execution

Test the preprocessing pipeline on five recordings:

    python -m src.preprocessing --limit 5

Process the entire dataset:

    python -m src.preprocessing

The pipeline generates spectrograms and corresponding emotion
labels inside the private processed directory.

---

## Week 2 - Music Emotion Classification

### Objective

Develop a deep learning pipeline to predict continuous arousal
and valence values from musical audio using Log-Mel spectrograms.

The task is formulated as multi-output regression, with both
emotion dimensions represented in the range [-1, 1].

- Arousal represents musical energy and intensity.
- Valence represents emotional positivity and negativity.

### Implementation

- Custom PyTorch Dataset and DataLoader.
- Training-set normalization.
- Convolutional Neural Networks (CNN).
- Transfer learning using ResNet18.
- Bidirectional Long Short-Term Memory (BiLSTM).
- Dynamic spectrogram augmentation.
- Emotion-aware and recording-aware weighted sampling.
- Early stopping and learning rate scheduling.
- Model checkpointing and evaluation.
- Emotion inference on unseen audio.

### Dataset Configuration

| Parameter | Value |
|---|---:|
| Training clips | 8661 |
| Validation clips | 1157 |
| Test clips | 1344 |
| Training recordings | 1441 |
| Validation recordings | 180 |
| Test recordings | 181 |
| Input dimensions | 1 x 128 x 431 |
| Output dimensions | 2 |
| Batch size | 16 |

Dataset splits are created at the recording level to prevent
overlapping clips from the same recording appearing in
multiple splits.

Normalization statistics are calculated exclusively from
the training dataset.

### Model Architectures

Six experimental configurations were evaluated.

1. Custom CNN with global average pooling.
2. Custom CNN V2 with frequency-aware pooling and spatial dropout.
3. Pretrained ResNet18 with transfer learning and fine-tuning.
4. CNN with bidirectional LSTM.
5. CNN with bidirectional LSTM and spectrogram augmentation.
6. CNN with bidirectional LSTM and balanced sampling.

### Data Augmentation

Dynamic augmentation was implemented to investigate model
robustness and generalization.

| Technique | Probability | Configuration |
|---|---:|---|
| Random gain | 50% | ±4 dB |
| Time masking | 30% | Up to 20 frames |
| Frequency masking | 30% | Up to 6 Mel bands |

Augmentation is applied exclusively during training.

### Balanced Sampling

The training dataset contains an uneven distribution of
emotion labels and recording durations.

A weighted sampling strategy was implemented using:

- A 5 x 5 arousal-valence density grid.
- Inverse square-root emotion frequency weighting.
- Inverse square-root recording frequency weighting.
- Weight clipping to limit excessive oversampling.

This strategy increases exposure to underrepresented
emotional regions while reducing the influence of longer
recordings.

### Validation Results

| Model | MAE | MSE | RMSE | R² | Pearson | CCC |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 0.1722 | 0.0474 | 0.2158 | 0.4462 | 0.6701 | 0.5812 |
| Custom CNN V2 | 0.1763 | 0.0497 | 0.2208 | 0.4196 | 0.6474 | 0.5550 |
| ResNet18 | 0.1810 | 0.0527 | 0.2269 | 0.3842 | 0.6167 | 0.5267 |
| CNN + BiLSTM | 0.1697 | 0.0461 | 0.2131 | 0.4617 | 0.6803 | 0.6177 |
| BiLSTM + Augmentation | 0.1764 | 0.0492 | 0.2193 | 0.4258 | 0.6541 | 0.5616 |
| **BiLSTM + Balanced Sampling** | **0.1649** | **0.0446** | **0.2096** | **0.4784** | **0.6967** | **0.6404** |

Metrics are averaged across arousal and valence.

### Final Selected Model

CNN + BiLSTM with balanced sampling achieved the lowest
validation MSE of 0.044643.

#### Architecture

```text
Log-Mel Spectrogram
        |
CNN Feature Extraction
        |
Frequency Averaging
        |
Bidirectional LSTM
        |
Temporal Average Pooling
        |
Fully Connected Regression Head
        |
Arousal and Valence
```

#### Training Configuration

| Parameter | Value |
|---|---|
| Trainable parameters | 200,610 |
| CNN channels | 32, 64, 128 |
| LSTM hidden size | 64 |
| LSTM layers | 1 |
| Bidirectional | Yes |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error |
| Dropout | 0.3 |
| Gradient clipping | 1.0 |
| Early stopping patience | 5 |
| Best epoch | 7 |
| Training strategy | Balanced sampling |
| Random seed | 42 |

#### Individual Validation Metrics

| Metric | Arousal | Valence |
|---|---:|---:|
| MAE | 0.1463 | 0.1835 |
| MSE | 0.0335 | 0.0558 |
| RMSE | 0.1831 | 0.2362 |
| R² | 0.6067 | 0.3502 |
| Pearson correlation | 0.7864 | 0.6071 |
| Concordance Correlation Coefficient | 0.7581 | 0.5227 |

The selected model achieved a recording-balanced validation
MSE of 0.03445.

### Experimental Findings

- The CNN + BiLSTM architecture improved validation performance
  over the original CNN.
- Balanced sampling achieved the best overall validation results.
- Validation MSE decreased by 5.81% compared with the original CNN.
- Valence CCC increased from 0.4328 to 0.5227.
- High-valence prediction MAE decreased by approximately 25.54%.
- Low-arousal prediction MAE decreased by approximately 20.41%.
- The tested augmentation configuration did not improve
  overall validation performance.

### Training Instructions

Complete the Week 1 preprocessing pipeline before training.

Install the required dependencies.

```bash
python -m pip install -r requirements.txt
```

For GPU acceleration, install a compatible CUDA-enabled
PyTorch build using the official PyTorch installation guide.

Compute training normalization statistics.

```bash
python -m src.dataset
```

Train the baseline CNN.

```bash
python -m src.train
```

Train the second CNN architecture.

```bash
python -m src.train_cnn_v2
```

Train the ResNet18 transfer learning model.

```bash
python -m src.train_resnet
```

Train the CNN + BiLSTM model.

```bash
python -m src.train_experiment --model bilstm
```

Train with dynamic spectrogram augmentation.

```bash
python -m src.train_experiment --model bilstm --augment
```

Train the final selected model using balanced sampling.

```bash
python -m src.train_experiment --model bilstm --balanced
```

### Audio Emotion Inference

The inference pipeline accepts audio clips between 5 and
15 seconds and predicts continuous arousal and valence scores
along with a heuristic mood description.

The model was trained and evaluated primarily on 10-second clips.

```bash
python -m src.predict --audio "path/to/audio.wav"
```

Inference requires the normalization statistics and the
trained balanced BiLSTM checkpoint.

### Notebook Overview

| Notebook | Purpose |
|---|---|
| 03_pytorch_dataset.ipynb | Dataset and DataLoader validation |
| 04_cnn_training_analysis.ipynb | CNN training analysis |
| 05_cnn_evaluation.ipynb | Baseline regression evaluation |
| 06_model_comparison.ipynb | Initial architecture comparison |
| 07_unseen_audio_inference.ipynb | Unseen audio and volume robustness |
| 08_augmentation_analysis.ipynb | Augmentation and emotion balancing |
| 09_final_model_selection.ipynb | Final comparison and model selection |

### Limitations

- Valence prediction remains more challenging than arousal.
- Extreme negative emotions have limited independent training
  examples.
- Predicted emotion values remain compressed towards the
  centre of the emotion space.
- Predictions exhibit sensitivity to recording volume.
- Unseen classical music experiments indicate limitations
  in generalization.
- Recording-level splits allow some artist overlap.
- Mood descriptions are derived from heuristic thresholds
  applied to regression outputs.

### Data and Model Storage

Datasets, processed features, normalization statistics,
trained checkpoints, inference audio and experimental
results are stored outside the Git repository using
the configured PRIVATE_ROOT directory.

```text
PRIVATE_ROOT/
├── Datasets/
├── processed/
├── checkpoints/
│   ├── custom_cnn/
│   ├── custom_cnn_v2/
│   ├── resnet18/
│   └── experiments/
├── pretrained_weights/
├── results/
└── test_audio/
```

Model weights and private audio files are excluded from
the repository. The training scripts can be used to
generate the required checkpoints locally.

### Project Progress

- [x] Week 1 - Audio DSP and dataset preprocessing
- [x] Week 2 - Music emotion prediction using deep learning
- [ ] Week 3 - Emotion-conditioned music generation
- [ ] Week 4 - Audio synthesis and interactive demo