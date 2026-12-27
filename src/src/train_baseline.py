import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

FEATURE_COLS = [
    "pitch_mean", "pitch_std", "pitch_range",
    "velocity_mean", "velocity_std", "duration_mean",
    "note_density", "tempo",
]
TARGET_NAMES = ["happy", "angry_tense", "sad", "calm"]

def main():
    df = pd.read_csv("data/features.csv")
    X = df[FEATURE_COLS].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")
        print(classification_report(y_test, preds, target_names=TARGET_NAMES))

if __name__ == "__main__":
    main()