"""Install newly trained bundles without overwriting existing models."""
import json
import shutil
from src.paths import AUDIO_CLASSIFIER, AUDIO_REGRESSOR, MIDI_ENSEMBLE, TRAINING, CONFIGS


def main():
    audio = TRAINING / "audio_classifier"
    reg = TRAINING / "audio_regressor"
    midi = TRAINING / "midi_ensemble"
    recipe = json.loads((CONFIGS / "recognition_recipe.json").read_text())
    bundles = [
        (AUDIO_CLASSIFIER, audio, [n + ".joblib" for n in
         list(recipe["audio"]["classifiers"]) + list(recipe["audio"]["regressors"])]),
        (AUDIO_REGRESSOR, reg, ["mert_ridge.joblib"]),
        (MIDI_ENSEMBLE, midi, ["config.json", "feature_classifier.joblib"] +
         [f"bigru_seed_{s}.pt" for s in recipe["midi"]["seeds"]]),
    ]
    for dest, source, names in bundles:
        if dest.exists():
            raise FileExistsError(f"Move existing bundle aside before installing: {dest}")
        for name in names:
            if not (source / name).is_file():
                raise FileNotFoundError(source / name)
    for dest, source, names in bundles:
        dest.mkdir(parents=True)
        for name in names:
            shutil.copyfile(source / name, dest / name)
    (AUDIO_CLASSIFIER / "config.json").write_text(json.dumps(recipe["audio"], indent=2))
    (AUDIO_REGRESSOR / "config.json").write_text(json.dumps(dict(name="audio_valence_arousal_regressor"), indent=2))
    print("Installed selected model bundles. Tokenizer artifacts are created by tokenization.")


if __name__ == "__main__":
    main()
