"""Independent checks of the song-level bootstrap, intervals, p-values and Holm correction."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.audio.classifier_selection import scores
from src import metrics as M


def _data(seed=0, songs=80, per=5, noise=0.4):
    rng = np.random.default_rng(seed)
    song = np.repeat(np.arange(songs), per).astype(str)
    y = np.repeat(rng.integers(0, 4, songs), per)
    a = np.where(rng.random(len(y)) < noise, rng.integers(0, 4, len(y)), y)
    return y, a, song, rng


def test_holm_matches_hand_computation():
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .06
    assert np.allclose(M.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert M.holm([0.5, 0.9]) == [1.0, 1.0]
    assert M.holm([0.2]) == [0.2]


def test_song_tables_reproduce_sklearn_metrics():
    y, a, song, _ = _data()
    s = scores(M._song_tables(y, a, song).sum(0))
    assert np.isclose(s["macro_f1"], f1_score(y, a, average="macro"))
    assert np.isclose(s["accuracy"], accuracy_score(y, a))
    assert np.isclose(s["balanced_accuracy"], balanced_accuracy_score(y, a))


def test_bootstrap_resamples_whole_songs_and_is_paired():
    y, a, song, _ = _data()
    b = np.where(np.random.default_rng(5).random(len(y)) < 0.5, y, a)          # strictly helpful edits
    out = M.paired_bootstrap(y, a, b, song, draws=300, seed=7)
    # replicate the first two draws by resampling rows song by song
    names, idx = np.unique(song, return_inverse=True)
    rng = np.random.default_rng(7)
    for _ in range(2):
        pick = rng.integers(len(names), size=len(names))
        rows = np.concatenate([np.nonzero(idx == k)[0] for k in pick])
        ref = f1_score(y[rows], b[rows], average="macro") - f1_score(y[rows], a[rows], average="macro")
        tab = scores(M._song_tables(y, b, song)[pick].sum(0))["macro_f1"] - scores(M._song_tables(y, a, song)[pick].sum(0))["macro_f1"]
        assert np.isclose(ref, tab)
    m = out["macro_f1"]
    assert np.isclose(m["delta"], f1_score(y, b, average="macro") - f1_score(y, a, average="macro"))
    assert m["ci_low"] > 0 and m["p_no_gain"] < 0.01


def test_bootstrap_null_cases():
    y, a, song, _ = _data()
    same = M.paired_bootstrap(y, a, a, song, draws=200)
    assert all(v["delta"] == 0 and v["ci_low"] == 0 and v["ci_high"] == 0 and v["p_no_gain"] == 1 for v in same.values())
    worse = M.paired_bootstrap(y, y, a, song, draws=200)
    assert worse["macro_f1"]["ci_high"] < 0 and worse["macro_f1"]["p_no_gain"] == 1
