"""Fresh-process check of the public interfaces on development data (no labels are passed).

Run as a separate process so nothing is pre-loaded (needs HF_HOME for the MERT-based regressor):
  python -m src.verify_inference          # -> results/verification/inference_examples.json

Uses DEAM development audio and EMOPIA validation MIDI only (never test data). The candidate
ranking demo ranks REAL development MIDI clips; it is a plumbing demonstration, not a result
about generated music. Labels are looked up only afterwards, to report agreement.
"""
from __future__ import annotations

import io
import json
import sys
import time
import zipfile

import numpy as np


def _check_probs(p):
    v = np.array([p[k] for k in ("happy", "angry", "sad", "calm")], float)
    return dict(finite=bool(np.isfinite(v).all()), in_range=bool(((v >= 0) & (v <= 1)).all()),
                sums_to_one=bool(abs(v.sum() - 1) < 1e-6), order=list(p))


def _expect_error(fn):
    try:
        fn()
    except Exception as e:                      # noqa: BLE001 - reported, not swallowed silently
        return dict(raised=type(e).__name__, message=str(e)[:160])
    return dict(raised=None)


def main(out_path):
    t_import = time.perf_counter()
    import pretty_midi
    from src import interfaces as I
    from src.audio.dataset import partition_rows
    from src.symbolic.pipeline import development_clips, read_clip_bytes
    import_s = time.perf_counter() - t_import
    report = dict(process="fresh python process", python=sys.executable, import_seconds=round(import_s, 2),
                  registry_defaults={d: I.model_registry()[d]["default"] for d in ("audio", "audio_regression", "audio_ranking", "symbolic")})

    # ---- audio: one DEAM development recording (bytes in memory; no label passed)
    frame, _ = partition_rows()
    song = sorted(frame.song.unique(), key=int)[10]
    source = frame[frame.song == song].source.iloc[0]
    from src.paths import DEAM_AUDIO
    with zipfile.ZipFile(DEAM_AUDIO) as z:
        data = z.read(source)
    t0 = time.perf_counter()
    a = I.predict_audio_emotion(io.BytesIO(data))
    audio_s = time.perf_counter() - t0
    va = I.predict_valence_arousal(io.BytesIO(data))
    truth = frame[frame.song == song][["valence", "arousal"]].astype(float).mean().round(3).to_dict()
    report["audio"] = dict(input=f"DEAM development song {song} (bytes)", seconds=round(audio_s, 2),
                           quadrant=a["quadrant"], probabilities=a["probabilities"], checks=_check_probs(a["probabilities"]),
                           valence=a["valence"], arousal=a["arousal"], windows=len(a.get("windows", [])),
                           predict_valence_arousal=va, model=a.get("model"),
                           annotation_mean_after_prediction=truth)

    # ---- symbolic: EMOPIA validation clips
    clips, table = development_clips()
    val = table[table.split == "validation"].sort_values("clip_id")
    pick = val.groupby("quadrant").head(2).clip_id.tolist()        # 8 clips, 2 per quadrant
    by_id = {c.clip_id: c for c in clips}
    blobs = read_clip_bytes([by_id[c] for c in pick])
    t0 = time.perf_counter()
    single = I.predict_symbolic_emotion(blobs[pick[0]])
    sym_s = time.perf_counter() - t0
    report["symbolic"] = dict(input=f"EMOPIA validation clip (bytes)", seconds=round(sym_s, 3), **single,
                              checks=_check_probs(single["probabilities"]))
    fast = I.predict_symbolic_emotion(blobs[pick[0]], model="midi_feature_classifier")
    report["symbolic_feature_classifier"] = dict(model=fast["model"], quadrant=fast["quadrant"],
                                                 probabilities=fast["probabilities"], checks=_check_probs(fast["probabilities"]),
                                                 default_used=single["model"] == I.model_registry()["symbolic"]["default"])
    ranking = {}
    for target in ("happy", "sad"):
        ranked = I.score_emotion_candidates([blobs[c] for c in pick], target)
        ranking[target] = [dict(rank=i + 1, clip=pick[r["index"]], score=round(r["score"], 4), predicted=r["predicted"],
                                annotated_quadrant=val.set_index("clip_id").quadrant[pick[r["index"]]])
                           for i, r in enumerate(ranked)]
    report["candidate_ranking_demo"] = dict(
        note="Ranks 8 REAL EMOPIA validation clips (2 per quadrant) by the target-class probability. "
             "Plumbing demonstration only; it says nothing about generated music.", targets=ranking)

    # ---- tokens: a synthetic MIDI made here (no label, no dataset file)
    pm = pretty_midi.PrettyMIDI(initial_tempo=100)
    inst = pretty_midi.Instrument(0)
    for i, pitch in enumerate([60, 64, 67, 72, 67, 64, 60, 55]):
        inst.notes.append(pretty_midi.Note(80, pitch, i * 0.3, i * 0.3 + 0.5))
    pm.instruments.append(inst)
    ids = I.encode_midi(pm)
    score = I.decode_tokens(ids)
    re_ids = I.encode_midi(score)
    cond = I.encode_midi(pm, emotion="calm")
    report["tokens"] = dict(input="synthetic 8-note MIDI built in this process", n_tokens=len(ids),
                            roundtrip_identical=ids == re_ids, decoded_notes=sum(len(t.notes) for t in score.tracks),
                            conditioned_prefix=cond[:2], conditioned_length=len(cond),
                            decode_strips_emotion_tokens=I.encode_midi(I.decode_tokens(cond)) == ids,
                            symbolic_prediction_on_synthetic=I.predict_symbolic_emotion(pm)["quadrant"])

    # ---- invalid inputs must fail clearly
    empty = pretty_midi.PrettyMIDI()
    report["invalid_inputs"] = dict(
        non_midi_bytes=_expect_error(lambda: I.predict_symbolic_emotion(b"not a midi file")),
        empty_midi=_expect_error(lambda: I.predict_symbolic_emotion(empty)),
        wrong_type=_expect_error(lambda: I.predict_symbolic_emotion(12345)),
        unknown_target=_expect_error(lambda: I.score_emotion_candidates([pm], "excited")),
        unknown_domain=_expect_error(lambda: I.score_emotion_candidates([pm], "happy", domain="video")),
        bad_emotion_token=_expect_error(lambda: I.encode_midi(pm, emotion="Q7")),
        unknown_model_version=_expect_error(lambda: I.predict_symbolic_emotion(pm, model="symbolic-9.9")),
        non_audio_bytes=_expect_error(lambda: I.predict_audio_emotion(io.BytesIO(b"\x00" * 100))),
    )
    report["all_invalid_inputs_raised"] = all(v["raised"] for v in report["invalid_inputs"].values())
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("import_seconds", "registry_defaults", "all_invalid_inputs_raised")}))


if __name__ == "__main__":
    from src.common import enter_root
    enter_root()
    from src.paths import VERIFICATION
    main(sys.argv[1] if len(sys.argv) > 1 else VERIFICATION / "inference_examples.json")
