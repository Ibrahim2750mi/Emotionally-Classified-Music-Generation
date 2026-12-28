# Emotion recognition methodology

The audio classifier averages two CatBoost probability vectors. One uses 200 acoustic descriptors and 109 musical features. The other adds 400 frozen MusiCNN features. The associated kernel ridge head predicts continuous valence and arousal. The separate MERT regressor combines layer-averaged MERT statistics with the 709 features and fits a ridge model per axis.

The spectrogram CNN uses 64-band log-Mel inputs pooled over consecutive groups of eight frames. Training statistics normalise each band. Early stopping uses validation MSE. The original checkpoint is unavailable and the orchestration has been reconstructed around the recovered training loop. Historical CNN scores are from saved predictions and do not describe a newly trained checkpoint.

The MIDI model combines a scaled logistic regression on 50 features with three BiGRU seeds over REMI chunks. The seeds use fixed epoch counts selected on development data. Chunk probabilities are averaged within clips and across seeds. The feature and sequence probabilities receive equal weight.

## Evaluation

DEAM contains 5,805 development windows and 655 historical test windows. Grouped out-of-fold results measure development performance. Earlier modules already used the historical test. The development refit is reported separately from the deployed train-partition classifier. EMOPIA uses 749 training, 159 validation and 163 independent test clips, with song and duplicate group isolation. The final MIDI ensemble was refit on training and validation after selection.

[Aggregate metrics](recognition_results.json) include per-class precision, recall, F1 and confusion matrices. The MIDI independent test recalls are 73.68% happy, 61.54% angry, 60.98% sad and 80.00% calm. Metrics were copied from saved evaluation reports. No locked test evaluation was repeated for these figures.

![Per-class precision and recall](figures/week2/precision_recall.png)

![Model comparison](figures/week2/model_comparison.png)

The model comparison mixes explicitly labelled validation, development and historical partitions. These scores are not directly interchangeable. Correlations in the README use 100 training songs and 332 windows. Windows from the same song are correlated.

See [setup](setup.md) for training and inference commands. Raw predictions and original datasets remain local because their redistribution terms have not been established.
