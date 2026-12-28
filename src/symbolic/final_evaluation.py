"""ONE-TIME evaluation of the selected MIDI emotion ensemble on the locked EMOPIA test partition.

Completed on 2026-12-21; results and the completion marker are in results/final_evaluation/emopia/.
The code is kept as the record of the procedure and stays guarded:
  * the exact confirmation string ``--confirm I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET``;
  * an existing ``results.json`` is never recomputed or overwritten;
  * the frozen selection and model bundle must exist before any test clip is read;
  * ``splits.load_splits(final=True)`` verifies the split file against the test lock.
The stored results also contain the train-only members (validated during selection); those
checkpoints were removed in the 2026-12-21 cleanup, so only the development-pool bundle is scored here.

  python -m src.symbolic.final_evaluation --confirm I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET
"""
from __future__ import annotations

import argparse
import zipfile

from src import metrics as M
from src.common import enter_root, load_json, save_frame, save_json, sha256_file, utc_now
from src.paths import EMOPIA_FINAL, MIDI_ENSEMBLE, SELECTION
from src.symbolic import splits as S
from src.symbolic.dataset import ARCHIVE, LABELS, QUADRANT_INDEX

CONFIRM = "I-UNDERSTAND-THIS-USES-THE-LOCKED-TEST-SET"
FINAL = EMOPIA_FINAL


def check_guards(confirm, final_dir=None, selection_path=None, bundle=None):
    """All refusals happen here, before any test data is read."""
    final_dir = final_dir or FINAL
    if confirm != CONFIRM:
        raise SystemExit(f"Refusing: pass --confirm {CONFIRM}")
    if (final_dir / "results.json").is_file():
        raise SystemExit("Final test already run; results are kept and never recomputed")
    selection = load_json(selection_path or SELECTION / "midi_selection.json")
    if not selection or selection.get("status") != "completed" or selection.get("recommended") != "F1-fusion":
        raise SystemExit("No frozen MIDI ensemble selection")
    bundle = bundle or MIDI_ENSEMBLE
    if not (bundle / "config.json").is_file() or not (bundle / "feature_classifier.joblib").is_file():
        raise SystemExit(f"Frozen MIDI ensemble bundle missing in {bundle}")
    return selection


def _test_table():
    table = S.load_splits(final=True)                      # verifies the lock fingerprint
    test = table[table.split == "test"].sort_values("clip_id").reset_index(drop=True)
    test["y"] = test.quadrant.map(QUADRANT_INDEX)
    return test


def _blobs(clip_ids):
    with zipfile.ZipFile(ARCHIVE) as z:
        return [z.read(f"EMOPIA_2.2/midis/{cid}.mid") for cid in clip_ids]


def run(confirm, log=print, final_dir=None, selection_path=None, bundle=None, runtime=None):
    final_dir = final_dir or FINAL
    selection = check_guards(confirm, final_dir, selection_path, bundle)
    if runtime is None:
        from src.symbolic.ensemble import MidiEmotionEnsemble
        runtime = MidiEmotionEnsemble(bundle or MIDI_ENSEMBLE)
    test = _test_table()
    y, songs = test.y.to_numpy(), test.song.to_numpy()
    p = runtime.probabilities(_blobs(test.clip_id))
    s = M.classification(y, p)
    s.update(M.axis_accuracy(y, p.argmax(1)))
    report = dict(created=utc_now(), model="F1-fusion", bundle=str(bundle or MIDI_ENSEMBLE), clips=len(test),
                  songs=int(test.song.nunique()), split_fingerprint=sha256_file(S.SPLITS), selection=selection,
                  primary="dev_pool_refit",
                  dev_pool_refit=dict(clip=s, song_weighted=M.classification(y, p, M.song_weights(songs))))
    final_dir.mkdir(parents=True, exist_ok=True)
    out = test[["clip_id", "song", "quadrant"]].copy()
    out[LABELS] = p
    save_frame(out, final_dir / "test_predictions_dev_pool_refit.csv")
    save_json(final_dir / "results.json", report)
    log(f"[Final MIDI test] macro F1={s['macro_f1']:.4f} accuracy={s['accuracy']:.4f} "
        f"balanced={s['balanced_accuracy']:.4f} (n={len(test)} clips, {report['songs']} songs)")
    return report


if __name__ == "__main__":
    enter_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--confirm", default="")
    run(p.parse_args().confirm)
