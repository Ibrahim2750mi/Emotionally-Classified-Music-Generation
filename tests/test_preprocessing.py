import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
import yaml

from src.preprocessing.audio_processing import aligned_windows, load_audio
from src.preprocessing.feature_extraction import log_mel, stft_power
from src.preprocessing.midi_processing import clip_identity
from src.preprocessing.prepare_dataset import assign_splits, prepare


CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/preprocessing.yaml").read_text())


def wave_bytes():
    rate = 8000
    t = np.arange(rate * 10) / rate
    wave = np.sin(2 * np.pi * 440 * t) * 0.5
    stream = io.BytesIO()
    sf.write(stream, np.column_stack([wave, wave]), rate, format="WAV")
    return stream.getvalue()


def test_spectrum_and_resampling():
    samples = load_audio(io.BytesIO(wave_bytes()), 16000)
    assert samples.shape == (160000,)
    power = stft_power(samples, 1024, 256)
    assert power.shape == (513, 622)
    assert abs(power[:, 5].argmax() * 16000 / 1024 - 440) < 16000 / 1024
    mel = log_mel(samples, CONFIG)
    assert mel.shape == (64, 622) and np.isfinite(mel).all()


def test_alignment_skips_gaps_without_shifting_time():
    v = {ms: 0.2 for ms in range(15000, 35000, 500)}
    a = dict(v)
    del a[15500]
    windows = list(aligned_windows(np.ones(35000), 1000, 10, v, a))
    assert len(windows) == 1
    assert windows[0][0] == 25000
    assert windows[0][2:] == pytest.approx((0.2, 0.2))
    assert not list(aligned_windows(np.zeros(35000), 1000, 10, v, a))


def test_song_groups_and_identity():
    songs = [str(i) for i in range(10)]
    splits = assign_splits(songs + songs, CONFIG)
    assert splits == assign_splits(reversed(songs), CONFIG)
    assert list(splits.values()).count("train") == 8
    assert clip_identity("midis/Q3_abc_def-123_10.mid") == ("Q3", "abc_def-123", "10")
    with pytest.raises(ValueError):
        clip_identity("unknown.mid")


def test_pipeline_from_archives(tmp_path):
    with ZipFile(tmp_path / "DEAM_audio.zip", "w") as audio:
        for song in range(3):
            audio.writestr(f"MEMD_audio/{song}.wav", wave_bytes())
    header = ",".join(f"sample_{ms}ms" for ms in range(0, 10000, 500))
    lines = [str(i) + "," + ",".join(["0.3"] * 20) for i in range(3)]
    with ZipFile(tmp_path / "DEAM_Annotations.zip", "w") as labels:
        for dimension in ["valence", "arousal"]:
            labels.writestr(f"annotations averaged per song/dynamic/{dimension}.csv",
                            "song_id," + header + "\n" + "\n".join(lines))
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    piano.notes.append(pretty_midi.Note(85, 60, 0.0, 0.5))
    midi.instruments.append(piano)
    stream = io.BytesIO()
    midi.write(stream)
    ids = ["Q1_abcdefghij0_0", "Q1_abcdefghij0_1", "Q2_abcdefghij1_0", "Q4_abcdefghij2_0"]
    with ZipFile(tmp_path / "EMOPIA_2.2.zip", "w") as archive:
        for key in ids:
            archive.writestr(f"EMOPIA_2.2/midis/{key}.mid", stream.getvalue())
        archive.writestr("EMOPIA_2.2/label.csv", "ID,4Q\n" + "\n".join(k + "," + k[1] for k in ids))
    output = tmp_path / "processed"
    summary = prepare(tmp_path, output, CONFIG)
    assert summary["deam"]["items"] == 3
    assert summary["emopia"]["songs"] == 3
    with (output / "emopia.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    paired = [r for r in rows if r["song"] == "abcdefghij0"]
    assert len(paired) == 2 and len({r["split"] for r in paired}) == 1
    with ZipFile(output / "notes.zip") as notes:
        event = json.loads(notes.read(rows[0]["feature"]))[0]
        assert event == pytest.approx([0.0, 0.5, 60, 85, 0])
    with pytest.raises(FileExistsError):
        prepare(tmp_path, output, CONFIG)


def test_processed_archives_and_partitions():
    """Audit every saved feature when the real dataset has been prepared."""
    from src.paths import PREPARED as output
    if not output.exists():
        pytest.skip("Regenerable cache absent: python -m src.preprocessing.prepare_dataset")
    summary = json.loads((output / "summary.json").read_text())
    cfg = summary["config"]
    frames = 1 + (cfg["sample_rate"] * cfg["clip_seconds"] - cfg["n_fft"]) // cfg["hop_length"]
    for dataset, filename in [("deam", "mel.zip"), ("emopia", "notes.zip")]:
        with (output / (dataset + ".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        partitions = {s: {r["song"] for r in rows if r["split"] == s} for s in ("train", "validation", "test")}
        assert all(partitions.values())
        assert sum(map(len, partitions.values())) == len({r["song"] for r in rows}) == summary[dataset]["songs"]
        with ZipFile(output / filename) as archive:
            assert len(archive.namelist()) == len(rows) == summary[dataset]["items"]
            assert set(archive.namelist()) == {r["feature"] for r in rows}
            for row in rows:
                payload = archive.read(row["feature"])
                if dataset == "deam":
                    matrix = np.load(io.BytesIO(payload), allow_pickle=False)
                    assert matrix.shape == (cfg["n_mels"], frames)
                    assert matrix.dtype == np.float32 and np.isfinite(matrix).all()
                    assert all(-1 <= float(row[d]) <= 1 for d in ("valence", "arousal"))
                else:
                    notes = np.asarray(json.loads(payload))
                    assert notes.shape == (int(row["notes"]), 5) and np.isfinite(notes).all()
                    assert np.all(notes[:, 1] > notes[:, 0])
                    assert np.all((notes[:, 2:] >= 0) & (notes[:, 2:] <= 127))
