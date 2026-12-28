"""Isolation tests: EMOPIA test lock, development-only artefacts and no identity inputs."""
import numpy as np
import pandas as pd
import pytest

from src.paths import EMOPIA_SPLITS, EMOPIA_TEST_LOCK, MIDI

LOCKED = EMOPIA_TEST_LOCK.is_file()


def test_guard_blocks_test_split():
    from src.symbolic.splits import TestLockedError, guard
    guard("train")
    guard("validation")
    with pytest.raises(TestLockedError):
        guard("test")
    guard("test", final=True)


@pytest.mark.skipif(not LOCKED, reason="EMOPIA split not prepared")
def test_load_splits_excludes_test_and_read_bytes_refuses_test():
    from src.symbolic import pipeline
    from src.symbolic.dataset import Clip
    from src.symbolic.splits import TestLockedError, load_splits
    table = load_splits()
    assert set(table.split) == {"train", "validation"}
    full = pd.read_csv(EMOPIA_SPLITS, dtype=str)
    test_id = full[full.split == "test"].clip_id.iloc[0]
    with pytest.raises(TestLockedError):
        pipeline.read_clip_bytes([Clip(test_id, "s", 1, "Q1", f"EMOPIA_2.2/midis/{test_id}.mid")])


@pytest.mark.skipif(not LOCKED, reason="EMOPIA split not prepared")
def test_split_partitions_are_song_and_group_disjoint():
    full = pd.read_csv(EMOPIA_SPLITS, dtype=str)
    assert (full.groupby("song").split.nunique() == 1).all()
    assert (full.groupby("group").split.nunique() == 1).all()


@pytest.mark.skipif(not LOCKED, reason="EMOPIA split not prepared")
def test_symbolic_artefacts_contain_no_test_clips():
    full = pd.read_csv(EMOPIA_SPLITS, dtype=str)
    test_ids = set(full.clip_id[full.split == "test"])
    for p in MIDI.glob("tokens_*.npz"):
        with np.load(p) as z:
            assert not (set(z["clip_ids"].tolist()) & test_ids)
    feats = MIDI / "symbolic_features.csv"
    if feats.is_file():
        assert not (set(pd.read_csv(feats, usecols=["clip_id"]).clip_id) & test_ids)


def test_symbolic_feature_table_has_no_identity_columns():
    feats = MIDI / "symbolic_features.csv"
    if not feats.is_file():
        pytest.skip("features not built")
    cols = set(pd.read_csv(feats, nrows=1).columns) - {"clip_id"}
    assert not cols & {"song", "group", "quadrant", "label", "y", "split", "youtube_id", "path", "filename"}
