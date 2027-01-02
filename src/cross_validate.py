"""Week 2: 5-fold cross-validation, a more reliable score than one fixed validation set.

Run from the project root:
    python src/cross_validate.py --model small_cnn      # trains 5 networks, one per fold
    python src/cross_validate.py --model resnet18
    python src/cross_validate.py --summary              # compares all finished models and the baseline

The songs are cut into 5 equal parts. Each part takes one turn as the held-out songs, while a new network
trains on the other four. So every song is scored once, by a network that never heard it.
A tenth of the training songs decides when to stop training, so the held-out songs play no part in that.
The 181 test songs are left out completely. Results go to models/cv/.
"""
import argparse

import numpy as np
import pandas as pd
import torch

import models
import train_classifier
from baseline import features, r2
from spectrogram_pipeline import PROCESSED
from train_classifier import FLOOR_DB, MODELS, TARGETS, load_data, predict, train

CV = MODELS / "cv"
FOLDS = 5


def assign_folds(clips, seed=42):
    """{song_id: fold}. Split by song, with the same mix of moods in every fold."""
    rng = np.random.default_rng(seed)
    fold = {}
    for _, group in clips.drop_duplicates("song_id").groupby("quadrant"):
        for position, song_id in enumerate(rng.permutation(group["song_id"].to_numpy())):
            fold[song_id] = position % FOLDS
    return fold


def early_stop_songs(song_ids, k):
    """A random tenth of the training songs, used only to decide when to stop."""
    songs = np.unique(song_ids)
    return np.random.default_rng(100 + k).choice(songs, len(songs) // 10, replace=False)


def usable_clips():
    clips = pd.read_csv(PROCESSED / "clips.csv")
    return clips[clips["split"] != "test"]


def run(name, device, max_epochs, only=range(FOLDS)):
    parts = load_data(device, ["train", "val"])
    x = torch.cat([parts["train"][0], parts["val"][0]])
    y = torch.cat([parts["train"][1], parts["val"][1]])
    ids = np.concatenate([parts["train"][2], parts["val"][2]])
    del parts
    folds = assign_folds(usable_clips())
    fold = np.array([folds[i] for i in ids])

    CV.mkdir(parents=True, exist_ok=True)
    train_classifier.MODELS = CV            # keeps the main models from being overwritten
    for k in only:
        held_out = fold == k
        stop = ~held_out & np.isin(ids, early_stop_songs(ids[~held_out], k))
        learn = ~held_out & ~stop
        pick = {s: torch.from_numpy(np.flatnonzero(m)).to(device) for s, m in
                [("train", learn), ("val", stop), ("held_out", held_out)]}
        data = {s: (x[pick[s]], y[pick[s]], None) for s in ("train", "val")}
        values = data["train"][0][::7].float().clamp(min=FLOOR_DB)
        data["mean"], data["std"] = values.mean().item(), values.std().item()
        del values
        print(f"{name} fold {k}: {learn.sum() // 4} songs to learn, {stop.sum() // 4} to stop, "
              f"{held_out.sum() // 4} held out", flush=True)
        result = train(name, k, data, device, max_epochs)
        saved = torch.load(CV / f"{name}_seed{k}.pt", map_location=device, weights_only=True)
        model = models.build(name, download=False).to(device)
        model.load_state_dict(saved["state"])
        prediction = predict(model, x[pick["held_out"]], saved["mean"], saved["std"]).cpu().numpy()
        truth = y[pick["held_out"]].cpu().numpy()
        np.savez(CV / f"{name}_fold{k}.npz", prediction=prediction, truth=truth, song=ids[held_out])
        print(f"{name} fold {k} done: R2 {r2(prediction, truth).round(3)}, {result['seconds']} s", flush=True)


def baseline_folds():
    clips = usable_clips()
    x = np.concatenate([features(np.load(PROCESSED / f"melspecs/{i}.npy").astype(np.float32))
                        for i in clips["song_id"].unique()])
    y, folds = clips[TARGETS].to_numpy(), assign_folds(clips)
    fold = clips["song_id"].map(folds).to_numpy()
    x = np.column_stack([(x - x.mean(axis=0)) / x.std(axis=0), np.ones(len(x))])
    for k in range(FOLDS):
        w = np.linalg.lstsq(x[fold != k], y[fold != k], rcond=None)[0]
        yield x[fold == k] @ w, y[fold == k], clips["song_id"].to_numpy()[fold == k]


def summary():
    per_song = lambda values, song: pd.DataFrame(values).groupby(song).mean().to_numpy()
    files = {name: {k: CV / f"{name}_fold{k}.npz" for k in range(FOLDS) if (CV / f"{name}_fold{k}.npz").exists()}
             for name in [*models.NAMES, "mert"]}
    files = {name: found for name, found in files.items() if found}
    # Only folds that every model has finished, so all are compared on the same songs.
    done = [k for k in range(FOLDS) if all(k in found for found in files.values())]
    print(f"folds compared: {[k + 1 for k in done]} of {FOLDS}")
    baseline = list(baseline_folds())
    results = {"baseline": [baseline[k] for k in done]}
    for name, found in files.items():
        results[name] = [(d["prediction"], d["truth"], d["song"]) for d in (np.load(found[k]) for k in done)]
    networks = [n for n in results if n != "baseline"]
    own = [n for n in networks if n != "mert"]
    for group in {tuple(own), tuple(networks)}:         # averages of several models
        if len(group) < 2:
            continue
        averaged = []
        for k in range(len(done)):
            _, truth, song = results[group[0]][k]
            assert all((results[n][k][2] == song).all() for n in group)
            averaged.append((np.mean([results[n][k][0] for n in group], axis=0), truth, song))
        results[" + ".join(group)] = averaged
    rows = []
    for name, parts in results.items():
        clip = np.array([r2(p, t) for p, t, _ in parts])
        songs = [(per_song(p, s), per_song(t, s)) for p, t, s in parts]
        song = np.array([r2(p, t) for p, t in songs])
        miss = np.array([np.abs(p - t).mean(axis=0) * 4 for p, t in songs])
        for i, target in enumerate(TARGETS):
            rows.append({"model": name, "target": target, "R2 clips": clip[:, i].mean(), "clips: spread": clip[:, i].std(ddof=1),
                         "R2 songs": song[:, i].mean(), "song: spread": song[:, i].std(ddof=1),
                         "lowest": song[:, i].min(), "highest": song[:, i].max(), "average miss (1-9)": miss[:, i].mean()})
    table = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 250)
    table.to_csv(CV / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=models.NAMES)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(FOLDS)), help="run only these folds")
    parser.add_argument("--max-epochs", type=int, default=50)
    args = parser.parse_args()
    if args.model:
        torch.backends.cudnn.benchmark = True
        run(args.model, torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.max_epochs, args.folds)
    if args.summary:
        summary()
