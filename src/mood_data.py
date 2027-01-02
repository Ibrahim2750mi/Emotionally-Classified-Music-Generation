"""Week 3: the data for the generator's second stage. EMOPIA plus PIAST-AT, each clip with valence, arousal and key.

Run from the project root, after label_emopia.py:
    python src/mood_data.py         # writes data/processed/mood_tokens.npz

PIAST-AT (huggingface.co/datasets/Hayeonbang/PIAST): three experts tagged each 30 s piano clip.
- Valence: high if two of three chose a happy or bright tag, low for sad, dark or tense, otherwise unknown.
- Arousal: nobody rated it, so it is an estimate by a scorer trained on EMOPIA's notes.
- Jazz is left out. Most of it is tagged positive, so the generator would learn "happy means jazz".
"""
import csv
from multiprocessing import Pool

import numpy as np
import pretty_midi

from emopia_keys import load_keys
from label_emopia import place
from note_features import midi_features
from piano_scorer import HIGH, MIDIS, parts
from spectrogram_pipeline import PROCESSED, ROOT
from tokens import encode, find_key

PIAST = ROOT / "data/piast"
POSITIVE, NEGATIVE = {"Happy", "Bright", "Playful", "Cute"}, {"Sad", "Dark", "Tense"}
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def read(path):
    midi = pretty_midi.PrettyMIDI(str(path))
    return encode(midi), midi_features(midi)


def main():
    old = np.load(PROCESSED / "emopia_tokens.npz")
    old = {k: old[k] for k in old.files}
    keys = load_keys()
    emopia_key = [(NOTES.index(keys[n].upper()), keys[n][0].isupper()) for n in old["name"]]

    with open(PIAST / "at_text.csv", encoding="utf8") as f:
        tags = {r["AudioFile"]: set(f"{r['Agreements_3']},{r['Agreements_2']}".split(",")) for r in csv.DictReader(f)}
    songs = set(old["song"])
    paths = [p for p in sorted((PIAST / "piast_at/midi").glob("*.mid*"))
             if p.stem in tags and "Jazz" not in tags[p.stem] and p.stem not in songs]     # never a song EMOPIA has too
    with Pool(3) as pool:
        emopia_facts = np.array([f for _, f in pool.map(read, [MIDIS / f"{n}.mid" for n in old["name"]], chunksize=16)])
        pieces, facts = zip(*pool.map(read, paths, chunksize=16))
    chance = np.stack([np.mean([m.fit(emopia_facts, np.isin(old["quarter"], q)).predict_proba(np.array(facts))[:, 1]
                                for view, m in parts().values() if view == 0], axis=0) for q in HIGH.values()], axis=1)
    sign = np.array([bool(tags[p.stem] & POSITIVE) - int(bool(tags[p.stem] & NEGATIVE)) for p in paths])
    values = np.stack([place(chance[:, 0], sign > 0), place(chance[:, 1], chance[:, 1] > 0.5)], axis=1)
    for s in (1, -1):       # spread each half over its own clips only
        values[sign == s, 0] = place(chance[sign == s, 0], np.full((sign == s).sum(), s > 0))
    values[sign == 0, 0] = np.nan

    # A tenth of the new clips is kept for validation too.
    new_validation = np.random.default_rng(42).random(len(paths)) < 0.1
    key = np.array(emopia_key + [find_key(p) for p in pieces])
    begin = np.concatenate([old["begin"], old["begin"][-1] + np.cumsum([len(p) for p in pieces])])
    np.savez_compressed(PROCESSED / "mood_tokens.npz", events=np.concatenate([old["events"], *pieces]), begin=begin,
                        name=np.concatenate([old["name"], [p.stem for p in paths]]), home=key[:, 0], major=key[:, 1].astype(bool),
                        values=np.concatenate([old["values"], values]).astype(np.float32),
                        validation=np.concatenate([old["validation"], new_validation]))
    print(f"EMOPIA {len(old['name'])} clips + PIAST-AT {len(paths)}: {(sign > 0).sum()} positive, {(sign < 0).sum()} negative, "
          f"{(sign == 0).sum()} with unknown valence")
    print(f"PIAST-AT in major: positive {key[len(emopia_key):, 1][sign > 0].mean():.0%}, negative {key[len(emopia_key):, 1][sign < 0].mean():.0%}")
    print(f"pedal: {np.mean([(p[:, 1] == 88).any() for p in pieces]):.0%} of PIAST-AT clips have it; "
          f"notes per clip {np.median([len(p) for p in pieces]):.0f}; validation {new_validation.sum()} new clips")


if __name__ == "__main__":
    main()
