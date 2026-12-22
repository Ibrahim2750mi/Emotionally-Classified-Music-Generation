# Local setup and reproduction

Install Python 3.11 and the dependencies in the README. Commands below run from the repository root in the activated environment. No dataset, model weights or prediction dumps are included.

## Obtain assets

Download DEAM audio and annotations from the [DEAM project](https://cvml.unige.ch/databases/DEAM/) and [EMOPIA 2.2](https://zenodo.org/records/5257995) under their respective terms. Place the archives at

```text
data/raw/DEAM_audio.zip
data/raw/DEAM_Annotations.zip
data/raw/EMOPIA_2.2.zip
```

MusiCNN is fetched from the [Essentia model server](https://essentia.upf.edu/models.html). The downloader checks the pinned SHA-256 and reuses a matching local graph. Review Essentia's terms before use.

```powershell
python -m scripts.download_musicnn
```

The [MERT model card](https://huggingface.co/m-a-p/MERT-v1-95M) specifies CC BY-NC 4.0. Use it only where those terms permit. The implementation pins revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`. MERT downloads are optional and require explicit permission in the command. The model uses Hugging Face custom code through Transformers. Set `HF_HOME` to choose a cache directory.

## Prepare and train

These commands perform full preprocessing and training. They can require substantial CPU time, disk space and memory. They do not score either locked test partition.

```powershell
python -m src.preprocessing.prepare_dataset
python -m scripts.initialize_splits
python -m src.audio.features
python -m src.audio.acoustic_cache build --split train
python -m src.audio.acoustic_cache build --split validation
python -c "from src.audio.dataset import audit; audit()"
python -m src.workflow tokenize
python -m src.symbolic.training features
python -m src.audio.mert_features export-manifest
python -m src.audio.mert_features extract --allow-download
python -m src.audio.classifier_training
python -m src.audio.regressor_training
python -m src.symbolic.ensemble_training
python -m scripts.export_models
```

Preparation creates fresh output and refuses to overwrite existing manifests that differ. The initial split procedure also checks MIDI integrity and duplicates. The feature extraction and MERT cache steps can be resumed. The selected recipes and fixed MIDI epoch counts are in `configs/recognition_recipe.json`. The export command refuses to overwrite existing model bundles. Refit models may differ numerically across software and devices.

To train the CNN separately, run `python -m src.audio.cnn_baseline_training --device cpu` or select `--device cuda`. The command writes a checkpoint and history to a fresh output directory. Use `--help` for options. A small real-data check is available with `--smoke --real-data` after split setup.

CPU execution is supported. MERT extraction and BiGRU training are faster with CUDA. Install a PyTorch CUDA wheel appropriate for your driver in a separate virtual environment, then install `requirements-gpu.txt`. Set `EMOTION_GPU_PYTHON` to that interpreter if using the workflow wrapper. A CUDA wheel index is available from [PyTorch](https://pytorch.org/get-started/locally/).

## Verification and paths

```powershell
python -m pytest -q
python -m src.audio.cnn_baseline_training --smoke --device cpu
python -m scripts.verify_week2
python -m scripts.verify_week2 --mert
python -m scripts.plot_results
```

The last inference option requires the cached MERT model. The verification script uses development audio and validation MIDI. Figures use published aggregate metrics. Historical evaluation markers prevent repeating the original locked evaluation.

Set `EMOTION_DATA_DIR`, `EMOTION_MODELS_DIR` and `EMOTION_RESULTS_DIR` to use other roots. Relative defaults are `data/`, `models/` and `results/`. The optional PowerShell wrapper uses the current Python or `EMOTION_PYTHON`. Optional SoundFont rendering requires a separately licensed file supplied through `EMOTION_SOUNDFONT`.
