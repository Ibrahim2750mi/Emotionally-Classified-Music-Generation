from pathlib import Path

import numpy as np
import pandas as pd


GROUP_COLUMNS = ["emotion", "target_arousal", "target_valence", "genre", "duration"]


def calculate_emotion_metrics(target, predicted):
    target = np.asarray(target, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if target.shape != (2,) or predicted.shape != (2,):
        raise ValueError("Expected an arousal and valence pair for each input.")
    if not np.isfinite([target, predicted]).all():
        raise ValueError("Emotion values must be finite.")

    difference = target - predicted
    target_norm = np.linalg.norm(target)
    predicted_norm = np.linalg.norm(predicted)
    cosine_similarity = np.nan

    if target_norm > 0.05 and predicted_norm > 0.05:
        cosine_similarity = np.dot(target, predicted) / (target_norm * predicted_norm)

    arousal_match, valence_match = np.sign(target) == np.sign(predicted)

    return {
        "emotion_distance": float(np.linalg.norm(difference)),
        "arousal_error": abs(difference[0]),
        "valence_error": abs(difference[1]),
        "cosine_similarity": cosine_similarity,
        "arousal_match": bool(arousal_match),
        "valence_match": bool(valence_match),
        "quadrant_match": bool(arousal_match and valence_match),
    }


def rank_candidates(candidates_df, audio_dir, predictor):
    required = GROUP_COLUMNS + ["seed", "filename"]
    missing = set(required).difference(candidates_df.columns)
    if missing:
        raise ValueError(f"Missing candidate columns: {sorted(missing)}")
    if candidates_df.empty or candidates_df[required].isna().any().any():
        raise ValueError("Candidate metadata is empty or incomplete.")
    if not candidates_df["filename"].is_unique:
        raise ValueError("Each candidate must have a unique filename.")
    if candidates_df.duplicated(GROUP_COLUMNS + ["seed"]).any():
        raise ValueError("Each seed must be unique within a generation request.")

    audio_dir = Path(audio_dir).resolve()
    results = []

    for row in candidates_df.to_dict("records"):
        audio_path = (audio_dir / row["filename"]).resolve()
        if audio_path.parent != audio_dir or audio_path.suffix.lower() != ".wav":
            raise ValueError(f"Invalid candidate filename: {row['filename']}")
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

        prediction = predictor.predict(audio_path)
        target = [row["target_arousal"], row["target_valence"]]
        predicted = [prediction["arousal"], prediction["valence"]]

        results.append({
            **row,
            "predicted_arousal": predicted[0],
            "predicted_valence": predicted[1],
            "predicted_mood": prediction["mood"],
            **calculate_emotion_metrics(target, predicted),
        })

    ranked = pd.DataFrame(results).sort_values(
        GROUP_COLUMNS + ["emotion_distance", "seed"],
        ignore_index=True,
    )
    ranked["rank"] = ranked.groupby(GROUP_COLUMNS, sort=False).cumcount() + 1
    return ranked


def select_best_candidates(ranked_df):
    return ranked_df.loc[ranked_df["rank"] == 1].reset_index(drop=True)


def summarize_generation(frame):
    return {
        "Mean Distance": frame["emotion_distance"].mean(),
        "Arousal MAE": frame["arousal_error"].mean(),
        "Valence MAE": frame["valence_error"].mean(),
        "Cosine Similarity": frame["cosine_similarity"].mean(),
        "Arousal Agreement (%)": 100 * frame["arousal_match"].mean(),
        "Valence Agreement (%)": 100 * frame["valence_match"].mean(),
        "Quadrant Agreement (%)": 100 * frame["quadrant_match"].mean(),
    }
