# Project progress

Week 1 completed DEAM and EMOPIA preparation, aligned log-Mel extraction, song-level splitting and training-only visualisations.

Week 2 completed audio classification, continuous regression, MIDI recognition and candidate ranking. The selected audio classifier uses CatBoost on musical and MusiCNN feature views. The continuous regressor uses MERT and ridge. MIDI recognition combines logistic regression and three BiGRU seeds.

The restored CNN now has a standalone training CLI, training-only normalisation, early stopping and CPU or CUDA support. Synthetic and small development-only smoke runs passed. The historical CNN checkpoint is unavailable. Its metrics come from stored predictions.

The submission adds portable asset setup, development-only inference checks, aggregate result figures and reproducible training instructions. See [recognition methodology](emotion_recognition.md) for measured results and limitations.
