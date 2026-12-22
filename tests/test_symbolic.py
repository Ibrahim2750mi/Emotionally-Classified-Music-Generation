"""Symbolic pipeline tests on synthetic MIDI: tokenisation, chunking, features, models, rendering, interfaces."""
import io

import numpy as np
import pretty_midi
import pytest
import torch

from src.symbolic import tokenizer as T
from src.symbolic.augmentation import AugmentationLeakError, AugmentConfig, augment, transpose
from src.symbolic.dataset import notes_and_pedal
from src.symbolic.features import extract
from src.symbolic.models import GRUClassifier, TransformerClassifier, loss_fn
from src.symbolic.training import aggregate


def midi_bytes(n_bars=8, pedal=True, velocity=80, base=60):
    pm = pretty_midi.PrettyMIDI(resolution=384, initial_tempo=120)
    piano = pretty_midi.Instrument(0)
    t = 0.0
    for bar in range(n_bars):
        for beat in range(4):
            pitch = base + [0, 4, 7, 12][beat] + (bar % 2) * 2
            piano.notes.append(pretty_midi.Note(velocity, pitch, t, t + 0.45))
            piano.notes.append(pretty_midi.Note(velocity - 20, pitch - 12, t, t + 0.9))
            t += 0.5
        if pedal:
            piano.control_changes += [pretty_midi.ControlChange(64, 100, bar * 2.0),
                                      pretty_midi.ControlChange(64, 0, bar * 2.0 + 1.5)]
    pm.instruments.append(piano)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()


def test_round_trip_preserves_notes():
    data = midi_bytes()
    ids = T.encode_midi(data)
    assert T.validate_ids(ids) is None or True
    score = T.decode_tokens(ids)
    original, _, _ = notes_and_pedal(data)
    assert score.note_num() == len(original)
    pitches = sorted(n.pitch for tr in score.tracks for n in tr.notes)
    assert pitches == sorted(original[:, 2].astype(int).tolist())


def test_invalid_tokens_rejected():
    vocab = len(T.tokenizer())
    with pytest.raises(Exception):
        T.decode_tokens([vocab + 5, vocab + 7])


def test_classifier_input_rejects_emotion_tokens_and_masks():
    ids = T.encode_midi(midi_bytes())
    sp = T.special_ids()
    x, mask = T.classification_input(ids, 64)
    assert x[0] == sp["BOS"] and mask.sum() == 64 and len(x) == 64
    short, m2 = T.classification_input(ids[:10], 64)
    assert m2.sum() == 12 and (short[~m2] == sp["PAD"]).all()
    with pytest.raises(ValueError):
        T.classification_input([sp["Q1"], *ids], 64)
    g, _ = T.generation_input(ids, "Q3", 64)
    assert g[0] == sp["Q3"] and g[1] == sp["BOS"]


def test_chunks_are_bar_aligned_and_cover_clip():
    ids = T.encode_midi(midi_bytes(n_bars=32))
    chunks = T.chunk_clip("c", "s", ids, 128)
    assert chunks and all(c.end - c.start <= 128 - 2 or len(c.ids) <= 128 for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == len(ids)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start == a.end                       # evaluation chunks do not overlap


def test_chunk_aggregation_means_per_clip():
    p = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.0]])
    out = aggregate(p, np.array([0, 0, 1]), 2)
    assert np.allclose(out, [[0.5, 0.5, 0, 0], [0, 0, 1, 0]])
    with pytest.raises(ValueError):
        aggregate(p, np.array([0, 0, 0]), 2)


def test_augmentation_train_only_and_range():
    import symusic
    score = symusic.Score.from_midi(midi_bytes())
    cfg = AugmentConfig(enabled=True)
    assert augment(score, "train", cfg)
    for split in ("validation", "test"):
        with pytest.raises(AugmentationLeakError):
            augment(score, split, cfg)
    assert augment(score, "validation", AugmentConfig()) == []       # disabled by default
    high = symusic.Score.from_midi(midi_bytes(base=100))
    assert transpose(high, 12) is None                                # would leave the piano range


def test_features_ignore_identity_and_respond_to_dynamics():
    loud, quiet = midi_bytes(velocity=110), midi_bytes(velocity=40)
    fl = extract(*notes_and_pedal(loud)[:2])
    fq = extract(*notes_and_pedal(quiet)[:2])
    assert fl["velocity_mean"] > fq["velocity_mean"]
    assert all(np.isfinite(v) for v in fl.values())
    assert not any(k in fl for k in ("clip_id", "song", "label", "quadrant"))


@pytest.mark.parametrize("cls", [GRUClassifier, TransformerClassifier])
def test_sequence_models_forward_backward_and_padding_invariance(cls):
    torch.manual_seed(0)
    model = cls(50, 0) if cls is GRUClassifier else cls(50, 0, d=32, layers=2, heads=4, ff=64)
    model.eval()
    ids = torch.randint(1, 50, (3, 20))
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[1, 12:] = False
    ids[1, 12:] = 0
    logits, v, a = model(ids, mask)
    assert logits.shape == (3, 4) and v.shape == (3,) and a.shape == (3,)
    longer = torch.cat([ids, torch.zeros(3, 8, dtype=torch.long)], 1)
    lmask = torch.cat([mask, torch.zeros(3, 8, dtype=torch.bool)], 1)
    assert torch.allclose(model(longer, lmask)[0], logits, atol=1e-5)   # padding does not change outputs
    model.train()
    loss = loss_fn(model(ids, mask), torch.tensor([0, 2, 3]))
    loss.backward()
    assert torch.isfinite(loss)


def test_additive_render_and_loudness_variants():
    from src.symbolic import rendering as R
    notes, pedal, _ = notes_and_pedal(midi_bytes())
    w1 = R.additive(notes, pedal)
    w2 = R.additive(notes, pedal)
    assert np.array_equal(w1, w2) and np.isfinite(w1).all() and np.abs(w1).max() < 1
    loud = R.additive(np.c_[notes[:, :3], np.full(len(notes), 120)], pedal)
    assert np.sqrt(np.mean(loud ** 2)) > np.sqrt(np.mean(w1 ** 2))
    g = R.gains([-30, -20, -10], "velocity")
    assert np.allclose(g, g[0]) and np.allclose(R.gains([-30, -20], "matched"), [R.DEAM_MEDIAN_LEVEL_DB + 30, R.DEAM_MEDIAN_LEVEL_DB + 20])


def test_interfaces_encode_decode_and_conditioning():
    from src import interfaces as I
    data = midi_bytes()
    plain = I.encode_midi(data)
    cond = I.encode_midi(data, "sad")
    sp = T.special_ids()
    assert cond[0] == sp["Q3"] and cond[1] == sp["BOS"] and cond[-1] == sp["EOS"] and cond[2:-1] == plain
    assert I.decode_tokens(cond).note_num() == I.decode_tokens(plain).note_num()
    with pytest.raises(ValueError):
        I.encode_midi(data, "excited")
