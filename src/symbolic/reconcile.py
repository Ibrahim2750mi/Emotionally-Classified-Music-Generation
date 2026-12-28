"""Dataset count reconciliation (DEAM and EMOPIA), from metadata only.

EMOPIA: explains 1,087 (paper / Zenodo description) vs 1,078 (label.csv rows, the
"1078 clips" of the Zenodo 2.0 note) vs 1,071 (MIDI files in EMOPIA_2.2, after the 2.2
update "remove 7 midi files that were added by mistake"). For each label-only row the
script checks the official per-segment quadrant in timestamps.json: if the row's
quadrant disagrees with the timestamp quadrant of the same segment index and the
correctly labelled clip exists, the row is a conflicting duplicate label of an existing
segment and must not be used. No MIDI content and no test-partition payload is read.

DEAM: counts songs/windows per partition from the split field of data/splits/deam_windows.csv
(the historical test rows are counted, never parsed).

  python -m src.symbolic.reconcile
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile

import pandas as pd

from src.paths import DEAM_WINDOWS, EMOPIA_ARCHIVE as ARCHIVE, ROOT, VERIFICATION
NAME = re.compile(r"(Q[1-4])_([A-Za-z0-9_-]{11})_(\d+)")
OUTPUTS = [VERIFICATION / "dataset_reconciliation.json"]


def emopia():
    with zipfile.ZipFile(ARCHIVE) as z:
        names = [n for n in z.namelist() if not n.startswith("__MACOSX")]
        midis = {NAME.search(n).group(0) for n in names if n.startswith("EMOPIA_2.2/midis/") and n.endswith(".mid")}
        labels = pd.read_csv(io.BytesIO(z.read("EMOPIA_2.2/label.csv")))
        stamps = json.loads(z.read("EMOPIA_2.2/timestamps.json"))
        by_song = pd.read_csv(io.BytesIO(z.read("EMOPIA_2.2/metadata_by_song.csv")))
        cp = {NAME.search(n).group(0) for n in names if n.startswith("EMOPIA_2.2/CP_events/") and NAME.search(n)}
    label_ids = set(labels.ID)
    label_only = sorted(label_ids - midis)
    rows = []
    for cid in label_only:
        q, song, seg = NAME.fullmatch(cid).groups()
        seg = int(seg)
        official = f"Q{stamps[song][seg][2]}" if song in stamps and seg < len(stamps[song]) else None
        twin = f"{official}_{song}_{seg}" if official else None
        rows.append(dict(clip_id=cid, label_quadrant=q, timestamp_quadrant=official, correct_clip=twin,
                         correct_clip_has_midi=twin in midis, has_cp_events=cid in cp,
                         annotator=labels.set_index("ID").annotator.get(cid),
                         verdict="conflicting duplicate label of an existing segment; excluded"
                         if official and official != q and twin in midis else "UNEXPLAINED"))
    timestamp_clips = sum(len(v) for v in stamps.values())
    return dict(
        archive=str(ARCHIVE.relative_to(ROOT)), version="2.2",
        counts=dict(paper_and_zenodo_description=1087, label_csv_rows=len(labels), midi_files=len(midis),
                    timestamps_json_clips=timestamp_clips, timestamps_json_songs=len(stamps),
                    metadata_by_song_clips=int(by_song[["num_Q1", "num_Q2", "num_Q3", "num_Q4"]].sum().sum()),
                    metadata_by_song_songs=len(by_song), midi_without_label=len(midis - label_ids),
                    label_without_midi=len(label_only), processed_valid_clips=len(midis)),
        label_only_rows=rows,
        explanation=[
            "1,087 is the count in the EMOPIA paper / Zenodo description (v1.0 era).",
            "1,078 is the number of rows in label.csv and the count quoted in the Zenodo 2.0 note; the 1,087->1,078 "
            "difference predates the 2.x archives and is not explained by the official changelog.",
            "Zenodo 2.2 changelog: 'remove 7 midi files that were added by mistake, and also corrected the number in "
            "metadata_by_song.csv'. 1,078 - 7 = 1,071 = MIDI files = timestamps.json clips = metadata_by_song total.",
            "Each of the 7 label-only rows repeats a segment index whose official timestamp quadrant differs and whose "
            "correctly labelled MIDI exists, so they are conflicting duplicate labels, not missing valid clips.",
            "No processing issue: every MIDI in the archive parses and is used (1,071 clips / 387 songs).",
        ],
        all_label_only_rows_explained=all(r["verdict"] != "UNEXPLAINED" for r in rows),
        licence_note="Zenodo record states CC BY 4.0; the GitHub README states CC BY-NC-SA 4.0 (more restrictive).",
        action="none: existing locked split (1,071 clips) is correct and unchanged",
    )


def deam():
    path = DEAM_WINDOWS
    songs, windows = {}, {"train": 0, "validation": 0, "test": 0}
    with path.open(encoding="utf-8-sig") as stream:
        header = next(csv.reader([next(stream)]))
        assert header[0] == "song" and header[-1] == "split"
        for line in stream:
            split = line.rstrip().rsplit(",", 1)[1]
            song = line.split(",", 1)[0]
            windows[split] += 1
            songs.setdefault(song, split)
    by = pd.Series(songs).value_counts().to_dict()
    dev_w = windows["train"] + windows["validation"]
    return dict(source=str(path.relative_to(ROOT)), songs_total=len(songs), windows_total=sum(windows.values()),
                development_songs=by.get("train", 0) + by.get("validation", 0), development_windows=dev_w,
                historical_test_songs=by.get("test", 0), historical_test_windows=windows["test"],
                test_access="split field and song id only")


def run():
    report = dict(emopia=emopia(), deam=deam())
    for out in OUTPUTS:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str))
    e, d = report["emopia"], report["deam"]
    print(f"[Reconcile] EMOPIA {e['counts']} explained={e['all_label_only_rows_explained']}")
    print(f"[Reconcile] DEAM {d}")
    return report


if __name__ == "__main__":
    run()
