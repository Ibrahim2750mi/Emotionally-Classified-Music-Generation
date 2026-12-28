"""Neural symbolic emotion recognition (BiGRU+attention, Transformer encoder) and model comparison.

Protocol ``inner-es-v2`` (fixed before any neural result existed):
  * early stopping / epoch selection on a song- and group-disjoint inner hold-out (~1/7) of
    the TRAINING partition; the validation partition is used only for comparison;
  * clip probability = mean of non-overlapping chunk probabilities;
  * 3 seeds per configuration; the deployable candidate is the seed ensemble;
  * the selected model is refit on train+validation for its frozen epoch count before the
    one-time locked test evaluation.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src import metrics as M
from src.common import Progress, Status, config_digest, load_json, save_frame, save_json, save_npz, tracked, utc_now, versions
from src.training import epoch_order, fit

from src.symbolic.augmentation import AugmentConfig
from src.symbolic.dataset import DATA, LABELS, OUT
from src.symbolic.models import build, loss_fn
from src.symbolic.pipeline import development_clips, load_tokens, read_clip_bytes, split_of
from src.symbolic.tokenizer import chunk_clip, classification_input, fingerprint, special_ids, tokenizer
from src.symbolic.training import STATUS, _flat, clip_table, evaluate, load_config

PROTOCOL = "inner-es-v2"


def device_of(name=None):
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def inner_split(table, seed=42, k=7):
    """Song/group-disjoint stratified hold-out of the training partition (early stopping only)."""
    tr = table[table.split == "train"].reset_index(drop=True)
    a, b = next(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(tr)), tr.y, tr.group))
    if set(tr.group.iloc[a]) & set(tr.group.iloc[b]):
        raise ValueError("Inner split leaks a song group")
    return tr.iloc[a].reset_index(drop=True), tr.iloc[b].reset_index(drop=True)


def augment_config(cfg=None):
    c = (cfg or load_config())["augmentation"]
    return AugmentConfig(enabled=True, transpositions=tuple(c["transpositions"]), tempo_factors=tuple(c["tempo_factors"]),
                         velocity_offsets=tuple(c["velocity_offsets"]))


def augmented_tokens(table, log, cfg=None):
    """REMI sequences of training-only augmentations, cached per tokenizer fingerprint and config."""
    import symusic
    from src.symbolic.augmentation import augment
    from src.symbolic.tokenizer import encode_midi
    acfg = augment_config(cfg)
    path = DATA / f"tokens_aug_{fingerprint()[:12]}_{config_digest(acfg.__dict__)[:8]}.npz"
    wanted = sorted(table.clip_id)
    cached = {}
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:            # read each array once
            ids_all, offs, owners_all = z["ids"], z["offsets"], z["clip_ids"].tolist()
        for cid, a, b in zip(owners_all, offs[:-1], offs[1:]):
            cached.setdefault(cid, []).append(ids_all[a:b])
        if set(wanted) <= set(cached):
            return {c: cached[c] for c in wanted}
    clips, _ = development_clips()
    by_id = {c.clip_id: c for c in clips}
    todo = sorted(set(wanted) | set(cached))
    blobs = read_clip_bytes([by_id[c] for c in todo if c not in cached])      # guard: never test
    ids, offsets, owners, out = [], [0], [], {}
    progress = Progress(len(todo), log, "Augmentation")
    for i, cid in enumerate(todo, 1):
        if i % 100 == 0:
            progress.step(100)
        if cid in cached:
            seqs = cached[cid]
        else:
            score = symusic.Score.from_midi(blobs[cid])
            seqs = [np.asarray(encode_midi(aug.dumps_midi()), np.int32) for _, aug in augment(score, split_of(cid), acfg)]
        for seq in seqs:
            out.setdefault(cid, []).append(seq)
            ids.append(seq)
            offsets.append(offsets[-1] + len(seq))
            owners.append(cid)
    save_npz(path, ids=np.concatenate(ids), offsets=np.asarray(offsets), clip_ids=np.asarray(owners, str))
    return {c: out.get(c, []) for c in wanted}


def chunk_tensors(table, sequences, length, overlap, extra=None):
    ids, masks, clip_index, labels = [], [], [], []
    for i, r in enumerate(table.itertuples()):
        for seq in [sequences[r.clip_id], *(extra.get(r.clip_id, []) if extra else [])]:
            for ch in chunk_clip(r.clip_id, r.song, [int(t) for t in seq], length, length // 2 if overlap else None):
                x, m = classification_input(ch.ids, length)
                ids.append(x)
                masks.append(m)
                clip_index.append(i)
                labels.append(r.y)
    return torch.tensor(np.stack(ids)), torch.tensor(np.stack(masks)), np.asarray(clip_index), torch.tensor(labels)


def chunk_arrays(split, length, overlap, cfg_tok=None):
    """Chunks of one development split (compatibility helper)."""
    table = clip_table()
    table = table[table.split == split].reset_index(drop=True)
    ids, masks, clip_index, labels = chunk_tensors(table, load_tokens(cfg_tok)["sequences"], length, overlap)
    return ids, masks, clip_index, labels, table, None


@torch.no_grad()
def chunk_probabilities(model, ids, masks, batch=128, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(ids), batch):
        logits, _, _ = model(ids[i:i + batch].to(device), masks[i:i + batch].to(device))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def aggregate(chunk_p, clip_index, n_clips):
    """Clip probability = mean of its non-overlapping chunk probabilities."""
    p = np.zeros((n_clips, 4))
    np.add.at(p, clip_index, chunk_p)
    counts = np.bincount(clip_index, minlength=n_clips)[:, None]
    if (counts == 0).any():
        raise ValueError("A clip has no evaluation chunk")
    return p / counts


def _train(kind, cfg, data, seed, device, log, label, checkpoint, validate_data=None, epochs=None):
    """Early stopping on ``validate_data`` (inner hold-out) or a fixed number of epochs (final refit)."""
    tr_ids, tr_mask, _, tr_y = data
    torch.manual_seed(seed)
    model = build(kind, len(tokenizer()), special_ids()["PAD"], cfg).to(device)
    steps = int(np.ceil(len(tr_ids) / cfg["batch"]))
    last = {"epoch": 0}

    def train_epoch(model, opt, epoch):
        last["epoch"] = epoch
        total, n, t0 = 0.0, 0, time.perf_counter()
        order = epoch_order(len(tr_ids), seed, epoch)
        for step, idx in enumerate(order.split(cfg["batch"]), 1):
            out = model(tr_ids[idx].to(device), tr_mask[idx].to(device))
            loss = loss_fn(out, tr_y[idx].to(device), cfg["aux_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{label}: non-finite loss at epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
            n += len(idx)
            if step % 50 == 0:
                rate = (time.perf_counter() - t0) / step
                log(f"{label} [Epoch {epoch}] step {step}/{steps} loss={total / n:.4f} ETA_epoch={rate * (steps - step):.0f}s")
        return dict(loss=total / n)

    if epochs is None:
        v_ids, v_mask, v_clip, v_table = validate_data
        y_val = v_table.y.to_numpy()

        def validate(model):
            p = aggregate(chunk_probabilities(model, v_ids, v_mask, device=device), v_clip, len(v_table))
            s = M.classification(y_val, p)
            return dict(score=s["macro_f1"], loss=s["log_loss"], accuracy=s["accuracy"])
        max_epochs, patience = cfg["max_epochs"], cfg["patience"]
    else:
        def validate(model):                       # fixed schedule: the latest epoch is always "best"
            return dict(score=float(last["epoch"]))    # (resume-safe: uses the true epoch number)
        max_epochs, patience = epochs, epochs + 1
    return fit(model, train_epoch=train_epoch, validate=validate, max_epochs=max_epochs, patience=patience,
               lr=cfg["lr"], weight_decay=cfg["weight_decay"], checkpoint=checkpoint, log=log, seed=seed,
               scheduler="cosine", warmup_epochs=cfg["warmup_epochs"], label=label)


def run_name(kind, augment, seed):
    return f"{'G2-bigru' if kind == 'gru' else 'G3-transformer'}{'-aug' if augment else ''}-seed{seed}"


def train_sequence(kind, log, seed=None, max_epochs=None, force=False, augment=False, device=None):
    cfg_all = load_config()
    cfg = dict(cfg_all[kind])
    if augment:                                  # same optimisation budget in gradient steps, roughly
        cfg["max_epochs"], cfg["patience"] = cfg["aug_max_epochs"], cfg["aug_patience"]
    if max_epochs:
        cfg["max_epochs"] = max_epochs
    seed = seed or cfg_all["seed"]
    device = device_of(device)
    name = run_name(kind, augment, seed)
    digest = config_digest(dict(cfg=cfg, tok=fingerprint(), protocol=PROTOCOL,
                                augment=augment_config(cfg_all).__dict__ if augment else None))
    folder = OUT / "sequence" / f"{name}-{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "results.json"
    if result_path.is_file() and not force and (load_json(result_path) or {}).get("status") == "completed":
        log(f"{name}: reusing completed result {result_path}")
        return load_json(result_path)
    status = Status(STATUS, "symbolic_recognition")
    with tracked(status, name, log, folder=str(folder)):
        L = cfg["context_length"]
        table = clip_table()
        inner_tr, inner_va = inner_split(table, cfg_all["seed"])
        val = table[table.split == "validation"].reset_index(drop=True)
        seqs = load_tokens()["sequences"]
        extra = augmented_tokens(inner_tr, log, cfg_all) if augment else None
        data = chunk_tensors(inner_tr, seqs, L, True, extra)
        iv = chunk_tensors(inner_va, seqs, L, False)
        va = chunk_tensors(val, seqs, L, False)
        log(f"{name}: {len(data[0])} training chunks ({len(inner_tr)} clips{', augmented' if augment else ''}), "
            f"inner hold-out {len(inner_va)} clips, validation {len(val)} clips; device={device}")
        t0 = time.perf_counter()
        model, history, best = _train(kind, cfg, data, seed, device, log, name, folder / "resume.pt",
                                      validate_data=(iv[0], iv[1], iv[2], inner_va))
        train_s = time.perf_counter() - t0
        params = int(sum(p.numel() for p in model.parameters()))
        torch.save(model.state_dict(), folder / "best.pt")
        t0 = time.perf_counter()
        p = aggregate(chunk_probabilities(model, va[0], va[1], device=device), va[2], len(val))
        infer_ms = 1000 * (time.perf_counter() - t0) / len(val)
        p_inner = aggregate(chunk_probabilities(model, iv[0], iv[1], device=device), iv[2], len(inner_va))
        inner_scores = M.classification(inner_va.y.to_numpy(), p_inner)
        res = evaluate(val.y.to_numpy(), p, val.song.to_numpy(),
                       dict(train_seconds=train_s, inference_ms_per_clip=infer_ms, parameters=params, best_epoch=best["epoch"],
                            epochs_run=len(history), seed=seed, config=cfg, augment=augment, protocol=PROTOCOL,
                            inner_holdout=dict(clips=len(inner_va), macro_f1=inner_scores["macro_f1"],
                                               accuracy=inner_scores["accuracy"], log_loss=inner_scores["log_loss"]),
                            tokenizer_fingerprint=fingerprint(), device=str(device), checkpoint=str(folder / "best.pt"),
                            versions=versions(), torch=torch.__version__, status="completed"))
        part = val[["clip_id", "song", "y"]].assign(model=name)
        part[LABELS] = p
        save_frame(part, folder / "validation_predictions.csv")
        save_frame(pd.DataFrame(history), folder / "history.csv")
        save_json(result_path, res)
        (folder / "resume.pt").unlink(missing_ok=True)
        log(f"{name}: validation macro F1={res['clip']['macro_f1']:.4f} acc={res['clip']['accuracy']:.4f} "
            f"inner F1={inner_scores['macro_f1']:.4f} (best epoch {best['epoch']}, {train_s / 60:.1f} min)")
    return res


def final_refit(kind, augment, seeds, epochs, log, device=None, out_dir=None):
    """Frozen configuration refit on train+validation for a fixed epoch count (one model per seed)."""
    cfg_all = load_config()
    cfg = dict(cfg_all[kind])
    device = device_of(device)
    table = clip_table()
    seqs = load_tokens()["sequences"]
    tr = table[table.split == "train"].reset_index(drop=True)
    extra = augmented_tokens(tr, log, cfg_all) if augment else None
    data = chunk_tensors(table, seqs, cfg["context_length"], True, extra)
    out_dir = out_dir or OUT / "final_models" / run_name(kind, augment, "ens")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for seed, n_epochs in zip(seeds, epochs):
        path = out_dir / f"bigru_seed_{seed}.pt" if kind == "gru" else out_dir / f"{kind}_seed_{seed}.pt"
        if not path.is_file():
            model, _, _ = _train(kind, cfg, data, seed, device, log, f"final {run_name(kind, augment, seed)}",
                                 path.with_suffix(".resume.pt"), epochs=int(n_epochs))
            torch.save(model.state_dict(), path)
            path.with_suffix(".resume.pt").unlink(missing_ok=True)
        paths.append(path)
    save_json(out_dir / "refit.json", dict(kind=kind, augment=augment, seeds=list(seeds), epochs=[int(e) for e in epochs],
                                            config=cfg, trained_on="EMOPIA train+validation (development pool)",
                                            clips=len(table), tokenizer_fingerprint=fingerprint(), created=utc_now(),
                                            torch=torch.__version__))
    return paths


def pilot(kind, log, batches=5, device=None):
    """Time training steps on the chosen device to estimate full training cost."""
    cfg = load_config()[kind]
    device = device_of(device)
    inner_tr, _ = inner_split(clip_table())
    tr_ids, tr_mask, _, tr_y = chunk_tensors(inner_tr, load_tokens()["sequences"], cfg["context_length"], True)
    model = build(kind, len(tokenizer()), special_ids()["PAD"], cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    model.train()
    t0 = time.perf_counter()
    for i in range(batches + 1):
        if i == 1:                                   # first step excluded (warm-up / kernel selection)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        idx = torch.arange(i * cfg["batch"], (i + 1) * cfg["batch"])
        loss = loss_fn(model(tr_ids[idx].to(device), tr_mask[idx].to(device)), tr_y[idx].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    per_batch = (time.perf_counter() - t0) / batches
    steps = int(np.ceil(len(tr_ids) / cfg["batch"]))
    est = dict(kind=kind, device=str(device), chunks=len(tr_ids), seconds_per_batch=per_batch,
               seconds_per_epoch=per_batch * steps * 1.15, max_epochs=cfg["max_epochs"],
               worst_case_minutes_per_seed=per_batch * steps * 1.15 * cfg["max_epochs"] / 60,
               parameters=int(sum(p.numel() for p in model.parameters())), finite_loss=bool(np.isfinite(float(loss.detach()))),
               peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None)
    log(f"Pilot {kind} on {device}: {per_batch:.3f}s/batch -> ~{est['seconds_per_epoch']:.0f}s/epoch; "
        f"worst case {est['worst_case_minutes_per_seed']:.1f} min/seed")
    save_json(OUT / "sequence" / f"pilot_{kind}_{device.type}.json", est)
    return est


# ------------------------------------------------------------- comparison
SELECTION_RULE = dict(
    primary="validation clip-level macro F1 (159 clips / 62 songs; never used for early stopping)",
    candidates="G1a, G1b, each neural configuration as its 3-seed ensemble, and F1-fusion (G1a + the neural "
               "ensemble with the best mean INNER hold-out macro F1, equal weights)",
    rule="keep the handcrafted logistic model unless a candidate exceeds it by more than 0.02 macro F1 "
         "(declared before neural training); song-level bootstrap intervals are reported, not used to select",
    ranking="separate recommendation by validation macro AUROC, then macro AP",
)


def _metrics_row(name, family, y, p, songs, extra=None):
    row = dict(model=name, family=family, **_flat(evaluate(y, p, songs)))
    row.update(extra or {})
    return row


def _bootstrap_interval(y, pred, songs, draws=2000, seed=42):
    from src.audio.classifier_selection import scores
    t = M._song_tables(np.asarray(y, int), np.asarray(pred, int), songs)
    rng = np.random.default_rng(seed)
    vals = [scores(t[rng.integers(len(t), size=len(t))].sum(0))["macro_f1"] for _ in range(draws)]
    return float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def compare(log):
    table = clip_table()
    val = table[table.split == "validation"].reset_index(drop=True)
    y, songs = val.y.to_numpy(), val.song.to_numpy()
    preds, rows, seed_rows, inner = {}, [], [], {}
    hc = pd.read_csv(OUT / "handcrafted" / "validation_predictions.csv")
    hc_info = load_json(OUT / "handcrafted" / "results.json", {})
    for name, g in hc.groupby("model"):
        preds[name] = g.set_index("clip_id").loc[val.clip_id][LABELS].to_numpy()
        info = hc_info.get("validation", {}).get(name, {})
        rows.append(_metrics_row(name, "handcrafted", y, preds[name], songs,
                                 {k: info.get(k) for k in ("train_seconds", "inference_ms_per_clip")}))
    groups = {}
    for path in sorted((OUT / "sequence").glob("*/results.json")):
        r = load_json(path)
        if not r or r.get("status") != "completed" or r.get("protocol") != PROTOCOL:
            continue
        base = run_name("gru" if "bigru" in path.parent.name else "transformer", bool(r.get("augment")), "X").rsplit("-seed", 1)[0]
        p = pd.read_csv(path.parent / "validation_predictions.csv").set_index("clip_id").loc[val.clip_id][LABELS].to_numpy()
        groups.setdefault(base, []).append((r, p))
        seed_rows.append(dict(model=base, seed=r["seed"], macro_f1=r["clip"]["macro_f1"], accuracy=r["clip"]["accuracy"],
                              balanced_accuracy=r["clip"]["balanced_accuracy"], macro_auroc=r["clip"]["macro_auroc"],
                              inner_macro_f1=r["inner_holdout"]["macro_f1"], best_epoch=r["best_epoch"],
                              train_seconds=r["train_seconds"], checkpoint=r["checkpoint"]))
    for base, runs in groups.items():
        name = f"{base}-ens{len(runs)}"
        preds[name] = np.mean([p for _, p in runs], axis=0)
        f1s = [r["clip"]["macro_f1"] for r, _ in runs]
        inner[name] = float(np.mean([r["inner_holdout"]["macro_f1"] for r, _ in runs]))
        rows.append(_metrics_row(name, "sequence", y, preds[name], songs, dict(
            seeds=len(runs), seed_macro_f1_mean=float(np.mean(f1s)),
            seed_macro_f1_sd=float(np.std(f1s, ddof=1)) if len(runs) > 1 else None, inner_macro_f1=inner[name],
            best_epochs=json.dumps([r["best_epoch"] for r, _ in runs]), parameters=runs[0][0]["parameters"],
            train_seconds=float(np.sum([r["train_seconds"] for r, _ in runs])),
            inference_ms_per_clip=float(np.mean([r["inference_ms_per_clip"] for r, _ in runs])))))
    fusion_member = max(inner, key=inner.get) if inner else None
    if fusion_member and "G1a-logistic" in preds:
        preds["F1-fusion"] = (preds["G1a-logistic"] + preds[fusion_member]) / 2
        rows.append(_metrics_row("F1-fusion", "fusion", y, preds["F1-fusion"], songs,
                                 dict(members=json.dumps(["G1a-logistic", fusion_member]))))
    results = pd.DataFrame(rows)
    ref = preds["G1a-logistic"].argmax(1)
    boot = []
    for name, p in preds.items():
        lo, hi = _bootstrap_interval(y, p.argmax(1), songs)
        results.loc[results.model == name, "clip_macro_f1_ci_low"] = lo
        results.loc[results.model == name, "clip_macro_f1_ci_high"] = hi
        if name != "G1a-logistic":
            comp = M.paired_bootstrap(y, ref, p.argmax(1), songs, draws=2000)
            boot.append(dict(model=name, **{f"{m}_{k}": v for m, d in comp.items() for k, v in d.items()}))
    boot = pd.DataFrame(boot)
    save_frame(results, OUT / "experiment_results.csv")
    save_frame(boot, OUT / "bootstrap_vs_logistic.csv")
    save_frame(pd.DataFrame(seed_rows), OUT / "seed_results.csv")
    pcs = [dict(model=r.model, label=c, precision=r[f"clip_{c}_precision"], recall=r[f"clip_{c}_recall"], f1=r[f"clip_{c}_f1"])
           for _, r in results.iterrows() for c in LABELS]
    save_frame(pd.DataFrame(pcs), OUT / "per_class_metrics.csv")
    parts = []
    for name, p in preds.items():
        part = val[["clip_id", "song", "y"]].assign(model=name)
        part[LABELS] = p
        parts.append(part)
    save_frame(pd.concat(parts), OUT / "validation_predictions_all.csv")
    indexed = results.set_index("model")
    hand = indexed.loc["G1a-logistic"]
    best = results.sort_values(["clip_macro_f1", "clip_balanced_accuracy"], ascending=False).iloc[0]
    recommended = best.model if best.clip_macro_f1 > hand.clip_macro_f1 + 0.02 else "G1a-logistic"
    ranking = results.sort_values(["clip_macro_auroc", "clip_macro_ap"], ascending=False).iloc[0].model
    cm = pd.DataFrame(json.loads(indexed.loc[recommended].clip_confusion), index=LABELS, columns=LABELS)
    cm.index.name = "true\\pred"
    cm.reset_index().to_csv(OUT / "confusion_matrix.csv", index=False)
    sel = dict(created=utc_now(), rule=SELECTION_RULE, best_by_validation=best.model, recommended=recommended,
               ranking_recommended=ranking, fusion_member=fusion_member, status="completed",
               test_evaluation="not run (locked)")
    save_json(OUT / "selection.json", sel)
    log(f"Symbolic recommendation: {recommended} (best validation: {best.model}; ranking: {ranking})")
    return results, sel
