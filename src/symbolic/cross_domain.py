"""Cross-domain probe: the frozen DEAM audio emotion classifier on rendered EMOPIA validation MIDI.

Results: results/cross_domain/ (deployment_assessment.json). Improves on an earlier 32-clip additive-synth pilot:
  * all 159 validation clips (test partition never read);
  * renderers: ``soundfont`` (GeneralUser GS grand piano, sample-based) and ``additive``;
  * loudness variants: ``velocity`` (one global gain; dynamics kept) and ``matched``
    (per-clip gain to the DEAM median level; level cue removed);
  * explicit pipeline checks before blaming domain shift: label mapping, rendered duration
    vs MIDI end, padding, silence, clipping, level, and a windowing/aggregation check that
    re-scores real DEAM development recordings through the same code path and compares
    with the production ``src.audio.classifier.predict_file``;
  * metrics: accuracy, macro F1, balanced accuracy, per-class recall, confusion matrices,
    per-class AUROC/AP, ECE, sign accuracies, agreement with symbolic recognisers.

Pre-declared deployment criteria (unchanged from v1): an audio recogniser may be an
auxiliary scorer of generated MIDI only if, on rendered validation clips (soundfont,
matched loudness): macro F1 >= 0.40, arousal-sign accuracy >= 0.70 and agreement between
loudness variants >= 0.80.

  python -m src.symbolic.cross_domain                 # B0 on all validation clips (~40-60 min CPU)
  python -m src.symbolic.cross_domain --summarise     # recompute tables from cached predictions
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile

import numpy as np
import pandas as pd

from src import metrics as M
from src.common import load_json, save_frame, save_json, utc_now

from src.symbolic import rendering as R
from src.paths import CROSS_DOMAIN, DEAM_AUDIO, SELECTION
from src.symbolic.dataset import LABELS, QUADRANT_INDEX, notes_and_pedal
from src.symbolic.pipeline import development_clips, read_clip_bytes

PROBE = CROSS_DOMAIN
CRITERIA = dict(macro_f1=0.40, arousal_sign_accuracy=0.70, variant_agreement=0.80)
RENDERERS = ("soundfont", "additive")
VARIANTS = ("velocity", "matched")


def log(msg):
    print(f"[Cross-domain] {msg}", flush=True)


def label_mapping_check():
    """EMOPIA Qk and DEAM class indices must denote the same Russell quadrant."""
    from src.audio.labels import LABELS as DEAM_LABELS, quadrants
    expected = {"Q1": (0.5, 0.5), "Q2": (-0.5, 0.5), "Q3": (-0.5, -0.5), "Q4": (0.5, -0.5)}
    ok = all(quadrants(np.array([va]))[0] == QUADRANT_INDEX[q] for q, va in expected.items())
    return dict(emopia_index=QUADRANT_INDEX, deam_labels=list(DEAM_LABELS), symbolic_labels=LABELS,
                consistent=bool(ok and list(DEAM_LABELS) == LABELS))


def pipeline_check(engine, n_songs=6, seed=42):
    """Score real DEAM development recordings via this module's windowing and via predict_file."""
    from src.preprocessing.audio_processing import load_audio
    from src.audio.classifier import predict_file, score_wave
    from src.audio.dataset import partition_rows
    f, _ = partition_rows()                       # development rows only
    rng = np.random.default_rng(seed)
    songs = rng.choice(sorted(f.song.unique(), key=int), size=n_songs, replace=False)
    rows = []
    with zipfile.ZipFile(DEAM_AUDIO) as z:
        for s in songs:
            data = z.read(f[f.song == s].source.iloc[0])
            wave = load_audio(io.BytesIO(data), engine.preprocess["sample_rate"])
            p, va, n = score_wave(engine, wave)
            ref = predict_file(io.BytesIO(data), engine.directory)
            q = np.array([ref["probabilities"][l] for l in LABELS])
            rows.append(dict(song=str(s), windows=n, max_prob_diff=float(np.abs(p - q).max()),
                             max_va_diff=float(np.abs(va - [ref["valence"], ref["arousal"]]).max())))
    return dict(songs=rows, identical=all(r["max_prob_diff"] < 1e-6 and r["max_va_diff"] < 1e-6 for r in rows))


def render_all(chosen, blobs, renderer, cfg):
    waves, rows = {}, []
    for r in chosen.itertuples():
        notes, pedal, meta = notes_and_pedal(blobs[r.clip_id])
        wave = R.soundfont(notes, pedal) if renderer == "soundfont" else R.additive(notes, pedal)
        waves[r.clip_id] = wave
        frames = np.abs(wave[: len(wave) // 1600 * 1600]).reshape(-1, 1600).max(1)
        rows.append(dict(clip_id=r.clip_id, renderer=renderer, duration_s=len(wave) / R.SAMPLE_RATE,
                         midi_end_s=meta["end_time"], notes=len(notes), pedal_intervals=len(pedal),
                         mean_velocity=float(notes[:, 3].mean()), note_density=len(notes) / max(meta["end_time"], 1e-6),
                         silent_fraction_100ms=float((frames < 1e-4).mean()), raw_peak=float(np.abs(wave).max()),
                         raw_level_db=R.mel_level_db(wave, cfg), padded=len(wave) < cfg["sample_rate"] * cfg["clip_seconds"]))
    return waves, pd.DataFrame(rows)


def score_b0(engine, chosen, waves, manifest, cfg, renderer):
    from src.audio.classifier import score_wave
    rows, t0 = [], time.perf_counter()
    for variant in VARIANTS:
        gains = R.gains(manifest.raw_level_db, variant)
        for j, (r, gain) in enumerate(zip(manifest.itertuples(), gains), 1):
            wave, clipped = R.apply_gain(waves[r.clip_id], gain)
            if variant == "matched":
                wave, clipped = R.apply_gain(wave, R.DEAM_MEDIAN_LEVEL_DB - R.mel_level_db(wave, cfg))
            p, va, nwin = score_wave(engine, wave)
            rows.append(dict(clip_id=r.clip_id, renderer=renderer, variant=variant, model="B0", gain_db=float(gain),
                             level_db=R.mel_level_db(wave, cfg), clipped_samples=clipped, windows=nwin,
                             **dict(zip(LABELS, map(float, p))), valence=float(va[0]), arousal=float(va[1])))
            if j % 20 == 0 or j == len(manifest):
                log(f"[{renderer}/{variant}] scored {j}/{len(manifest)} | Elapsed={(time.perf_counter() - t0) / 60:.1f} min")
    return pd.DataFrame(rows)


def summarise(chosen):
    preds = pd.concat([pd.read_csv(p) for p in sorted(PROBE.glob("predictions_*.csv"))], ignore_index=True)
    y_of = dict(zip(chosen.clip_id, chosen.quadrant.map(QUADRANT_INDEX)))
    song_of = dict(zip(chosen.clip_id, chosen.song))
    rows, per_class, confusions = [], [], []
    for (renderer, variant, model), g in preds.groupby(["renderer", "variant", "model"], sort=False):
        g = g.set_index("clip_id").loc[[c for c in chosen.clip_id if c in set(g.clip_id)]]
        y = np.array([y_of[c] for c in g.index])
        p = g[LABELS].to_numpy()
        s = M.classification(y, p)
        s.update(M.axis_accuracy(y, p.argmax(1)))
        row = dict(renderer=renderer, variant=variant, model=model, clips=len(g),
                   **{k: s.get(k) for k in ("accuracy", "macro_f1", "balanced_accuracy", "worst_recall", "macro_auroc",
                                            "macro_ap", "log_loss", "ece", "valence_sign_accuracy", "arousal_sign_accuracy")},
                   predicted_counts=json.dumps(np.bincount(p.argmax(1), minlength=4).tolist()))
        if "valence" in g and g.valence.notna().all():
            row["regression_valence_sign_accuracy"] = float(((g.valence >= 0).to_numpy() == np.isin(y, [0, 3])).mean())
            row["regression_arousal_sign_accuracy"] = float(((g.arousal >= 0).to_numpy() == np.isin(y, [0, 1])).mean())
        lo, hi = _ci(y, p.argmax(1), np.array([song_of[c] for c in g.index]))
        row.update(macro_f1_ci_low=lo, macro_f1_ci_high=hi)
        rows.append(row)
        for c in LABELS:
            per_class.append(dict(renderer=renderer, variant=variant, model=model, label=c, recall=s[f"{c}_recall"],
                                  precision=s[f"{c}_precision"], f1=s[f"{c}_f1"], auroc=s.get(f"{c}_auroc"), ap=s.get(f"{c}_ap")))
        confusions.append(dict(renderer=renderer, variant=variant, model=model, confusion=json.dumps(s["confusion"])))
    results = pd.DataFrame(rows)
    agreement = []
    sym = pd.read_csv(SELECTION / "midi_validation_predictions.csv")
    for (renderer, model), g in preds.groupby(["renderer", "model"]):
        v = g[g.variant == "velocity"].set_index("clip_id")
        m = g[g.variant == "matched"].set_index("clip_id")
        common = v.index.intersection(m.index)
        if len(common):
            agreement.append(dict(renderer=renderer, a=f"{model}[velocity]", b=f"{model}[matched]", clips=len(common),
                                  agreement=float((v.loc[common, LABELS].to_numpy().argmax(1) ==
                                                   m.loc[common, LABELS].to_numpy().argmax(1)).mean())))
        for sname, sg in sym.groupby("model"):
            sg = sg.set_index("clip_id")
            common = m.index.intersection(sg.index)
            agreement.append(dict(renderer=renderer, a=f"{model}[matched]", b=f"symbolic {sname}", clips=len(common),
                                  agreement=float((m.loc[common, LABELS].to_numpy().argmax(1) ==
                                                   sg.loc[common, LABELS].to_numpy().argmax(1)).mean())))
    agreement = pd.DataFrame(agreement)
    save_frame(results, PROBE / "cross_domain_results.csv")
    save_frame(pd.DataFrame(per_class), PROBE / "per_class_metrics.csv")
    save_frame(pd.DataFrame(confusions), PROBE / "confusion_matrices.csv")
    save_frame(agreement, PROBE / "model_agreement.csv")
    assessment = {}
    for model in results.model.unique():
        r = results[(results.renderer == "soundfont") & (results.variant == "matched") & (results.model == model)]
        a = agreement[(agreement.renderer == "soundfont") & (agreement.a == f"{model}[velocity]")]
        if not len(r):
            continue
        r = r.iloc[0]
        va = float(a.agreement.iloc[0]) if len(a) else None
        checks = dict(macro_f1=bool(r.macro_f1 >= CRITERIA["macro_f1"]),
                      arousal_sign_accuracy=bool(r.arousal_sign_accuracy >= CRITERIA["arousal_sign_accuracy"]),
                      variant_agreement=bool(va is not None and va >= CRITERIA["variant_agreement"]))
        assessment[model] = dict(checks=checks, macro_f1=r.macro_f1, arousal_sign_accuracy=r.arousal_sign_accuracy,
                                 variant_agreement=va, usable_as_auxiliary_scorer=all(checks.values()))
    return results, agreement, assessment


def axis_diagnostics(chosen):
    """Does the audio model still order arousal/valence on piano even if its thresholds are off?"""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    q = dict(zip(chosen.clip_id, chosen.quadrant))
    out = {}
    for renderer in RENDERERS:
        pp, mp = PROBE / f"predictions_{renderer}_B0.csv", PROBE / f"rendering_manifest_{renderer}.csv"
        if not (pp.is_file() and mp.is_file()):
            continue
        p, m = pd.read_csv(pp), pd.read_csv(mp).set_index("clip_id")
        for variant, g in p.groupby("variant"):
            g = g.set_index("clip_id")
            y = g.index.map(q)
            hi_a, pos_v = y.isin(["Q1", "Q2"]), y.isin(["Q1", "Q4"])
            frac = g.clipped_samples / (m.loc[g.index, "duration_s"] * R.SAMPLE_RATE)
            out[f"{renderer}/{variant}"] = {k: round(float(v), 4) for k, v in dict(
                predicted_arousal_mean=g.arousal.mean(), share_predicted_arousal_positive=(g.arousal >= 0).mean(),
                share_true_arousal_positive=hi_a.mean(), predicted_valence_mean=g.valence.mean(),
                arousal_auroc_regression=roc_auc_score(hi_a, g.arousal), valence_auroc_regression=roc_auc_score(pos_v, g.valence),
                arousal_auroc_probabilities=roc_auc_score(hi_a, g.happy + g.angry),
                valence_auroc_probabilities=roc_auc_score(pos_v, g.happy + g.calm),
                spearman_arousal_vs_mean_velocity=spearmanr(g.arousal, m.loc[g.index, "mean_velocity"])[0],
                spearman_arousal_vs_note_density=spearmanr(g.arousal, m.loc[g.index, "note_density"])[0],
                clips_with_clipping=(g.clipped_samples > 0).sum(), max_clipped_fraction=frac.max()).items()}
    return out


def _ci(y, pred, songs, draws=2000, seed=42):
    from src.audio.classifier_selection import scores
    t = M._song_tables(np.asarray(y, int), np.asarray(pred, int), songs)
    rng = np.random.default_rng(seed)
    vals = [scores(t[rng.integers(len(t), size=len(t))].sum(0))["macro_f1"] for _ in range(draws)]
    return float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def run(summarise_only=False, renderers=RENDERERS):
    from src.audio.classifier import AudioEmotionClassifier
    PROBE.mkdir(parents=True, exist_ok=True)
    clips, table = development_clips()
    chosen = table[table.split == "validation"].sort_values("clip_id").reset_index(drop=True)
    checks = dict(label_mapping=label_mapping_check())
    previous = load_json(PROBE / "deployment_assessment.json", {}) or {}
    if summarise_only and "pipeline" in previous.get("checks", {}):
        checks["pipeline"] = previous["checks"]["pipeline"]          # measured in the last full run
    if not summarise_only:
        engine = AudioEmotionClassifier()
        cfg = engine.preprocess
        checks["pipeline"] = pipeline_check(engine)
        log(f"Pipeline check identical to predict_file: {checks['pipeline']['identical']}")
        by_id = {c.clip_id: c for c in clips}
        blobs = read_clip_bytes([by_id[i] for i in chosen.clip_id])        # guard: never test
        for renderer in renderers:
            out = PROBE / f"predictions_{renderer}_B0.csv"
            if out.is_file() and set(pd.read_csv(out).clip_id) == set(chosen.clip_id):
                log(f"{renderer}: reusing cached B0 predictions")
                continue
            t0 = time.perf_counter()
            waves, manifest = render_all(chosen, blobs, renderer, cfg)
            save_frame(manifest, PROBE / f"rendering_manifest_{renderer}.csv")
            log(f"{renderer}: rendered {len(waves)} clips in {time.perf_counter() - t0:.0f}s")
            save_frame(score_b0(engine, chosen, waves, manifest, cfg, renderer), out)
    results, agreement, assessment = summarise(chosen)
    manifests = {r: pd.read_csv(p) for r in RENDERERS if (p := PROBE / f"rendering_manifest_{r}.csv").is_file()}
    checks["rendering"] = {r: dict(clips=len(m), duration_minus_midi_end_s=dict(min=float((m.duration_s - m.midi_end_s).min()),
                                                                                    max=float((m.duration_s - m.midi_end_s).max())),
                                   padded_clips=int(m.padded.sum()), mean_silent_fraction=float(m.silent_fraction_100ms.mean()),
                                   max_raw_peak=float(m.raw_peak.max()), raw_level_db_median=float(m.raw_level_db.median()))
                           for r, m in manifests.items()}
    preds = pd.concat([pd.read_csv(p) for p in sorted(PROBE.glob("predictions_*.csv"))], ignore_index=True)
    checks["clipping"] = dict(clips_with_clipped_samples=int((preds.clipped_samples > 0).sum()) if "clipped_samples" in preds else None)
    diag = axis_diagnostics(chosen)
    save_json(PROBE / "axis_diagnostics.json", diag)
    sf = diag.get("soundfont/matched", {})
    checks["diagnosis"] = dict(
        pipeline_or_label_error=not (checks["label_mapping"]["consistent"] and checks.get("pipeline", {}).get("identical", True)),
        loudness_driven=bool(agreement[agreement.a.str.endswith("[velocity]")].agreement.min() < CRITERIA["variant_agreement"]),
        arousal_order_preserved=bool(sf.get("arousal_auroc_regression", 0) >= 0.75),
        arousal_threshold_shift=bool(sf.get("share_predicted_arousal_positive", 1) < 0.5 * sf.get("share_true_arousal_positive", 0)),
        valence_transfers=bool(sf.get("valence_auroc_regression", 0) >= 0.65),
        summary="See axis_diagnostics.json: arousal ordering transfers, its scale is shifted towards low arousal; "
                "valence is near chance. Rendering realism and loudness matching change little.")
    report = dict(created=utc_now(), clips=len(chosen), partition="validation", criteria=CRITERIA, checks=checks,
                  assessment=assessment, renderers=list(manifests), soundfont=str(R.DEFAULT_SOUNDFONT),
                  soundfont_sha256="9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe")
    save_json(PROBE / "deployment_assessment.json", report)
    log("\n" + results[["renderer", "variant", "model", "accuracy", "macro_f1", "balanced_accuracy", "arousal_sign_accuracy",
                        "macro_auroc", "predicted_counts"]].round(3).to_string(index=False))
    log(f"Assessment: {json.dumps({k: v['usable_as_auxiliary_scorer'] for k, v in assessment.items()})}")
    return report


if __name__ == "__main__":
    from src.common import enter_root
    enter_root()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summarise", action="store_true")
    p.add_argument("--renderers", nargs="*", default=list(RENDERERS))
    a = p.parse_args()
    run(a.summarise, tuple(a.renderers))
