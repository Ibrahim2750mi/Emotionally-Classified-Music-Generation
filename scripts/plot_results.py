"""Plot the published aggregate results without reading recordings or predictions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "docs/recognition_results.json").read_text())
    out = ROOT / "docs/figures/week2"
    out.mkdir(parents=True, exist_ok=True)
    rows, labels = data["classification"], [x.title() for x in data["labels"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, idx in zip(axes, (0, 3)):
        cm = np.array(rows[idx]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                        color="white" if cm[i,j] > cm.max()/2 else "black")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=labels, yticklabels=labels,
               xlabel="Predicted", ylabel="True", title="Audio historical" if idx == 0 else "MIDI independent")
        ax.tick_params(axis="x", labelrotation=30)
    fig.savefig(out / "confusion.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
    for ax, idx in zip(axes, (0, 3)):
        for offset, metric in ((-.18,"precision"),(.18,"recall")):
            ax.bar(np.arange(4)+offset, [rows[idx]["per_class"][k][metric] for k in data["labels"]],
                   width=.35, label=metric.title())
        ax.set(xticks=range(4), xticklabels=labels, ylim=(0,1), ylabel="Score",
               title="Audio historical" if idx == 0 else "MIDI independent")
        ax.legend()
    fig.savefig(out / "precision_recall.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    indexes = [8, 2, 0, 5, 4, 3]
    ax.barh(range(len(indexes)), [rows[i]["macro_f1"] for i in indexes], color="#267e83")
    ax.set(yticks=range(len(indexes)), yticklabels=[rows[i]["name"] for i in indexes], xlabel="Macro F1", xlim=(0,1))
    fig.savefig(out / "model_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
