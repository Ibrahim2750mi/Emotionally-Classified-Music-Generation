"""Unit tests for tempo carry-over during mid-piece MIDI slicing and REMI round-trip."""

from __future__ import annotations

import unittest
from pathlib import Path

from symusic import Note, Score, Tempo, TimeSignature, Track

from src.generation.tokenizer import (
    build_tokenizer,
    decode_tokens,
    encode_score,
    get_tempo_at,
    measure_score_duration_sec,
    slice_score_window,
)
from src.utils import load_config


class TempoRoundTripTests(unittest.TestCase):
    """Verify active tempo at window start survives slice -> encode -> decode."""

    def setUp(self) -> None:
        self.cfg = load_config("configs/default.yaml")
        self.tokenizer = build_tokenizer(self.cfg)
        self.tempo_bin_tolerance = (250.0 - 40.0) / 32.0 + 1.0

    def _build_two_tempo_score(self, bpm1: float = 95.0, bpm2: float = 155.0) -> Score:
        score = Score(480, ttype="tick").to("second")
        score.tempos.append(Tempo(0.0, bpm1, ttype="second"))
        score.tempos.append(Tempo(8.0, bpm2, ttype="second"))
        score.time_signatures.append(TimeSignature(0.0, 4, 4, ttype="second"))
        track = Track(program=0, is_drum=False, name="Piano", ttype="second")
        t = 0.0
        step = 0.4
        i = 0
        while t < 24.0:
            pitch = 60 + (i % 8)
            track.notes.append(Note(t, 0.35, pitch, 80, ttype="second"))
            t += step
            i += 1
        score.tracks.append(track)
        return score

    def test_mid_piece_slice_preserves_second_tempo_at_t0(self) -> None:
        score_sec = self._build_two_tempo_score(bpm1=95.0, bpm2=155.0)
        t_start = 10.0  # Strictly after the t=8.0s tempo change to 155 BPM.
        expected_bpm = get_tempo_at(score_sec, t_start)
        self.assertAlmostEqual(expected_bpm, 155.0, places=2)

        sliced_tick = slice_score_window(score_sec, t_start=t_start, window_sec=10.0)
        self.assertIsNotNone(sliced_tick)
        assert sliced_tick is not None

        ids = encode_score(self.tokenizer, sliced_tick)
        decoded_tick = decode_tokens(self.tokenizer, ids)
        decoded_sec = decoded_tick.to("second")

        self.assertGreater(len(decoded_sec.tempos), 0)
        decoded_bpm_t0 = get_tempo_at(decoded_sec, 0.0)
        self.assertLessEqual(abs(decoded_bpm_t0 - expected_bpm), self.tempo_bin_tolerance)
        self.assertGreater(measure_score_duration_sec(decoded_tick), 7.5)

    def test_out_of_range_pitch_window_is_rejected(self) -> None:
        score_sec = self._build_two_tempo_score()
        score_sec.tracks[0].notes.append(Note(1.0, 0.5, 115, 80, ttype="second"))
        sliced = slice_score_window(score_sec, t_start=0.0, window_sec=10.0)
        self.assertIsNone(sliced)

    def test_real_vgmidi_mid_piece_if_present(self) -> None:
        sample = Path(
            "data/raw/vgmidi/labelled/midi/"
            "Banjo-Kazooie_N64_Banjo-Kazooie_Boggys Igloo Happy.mid"
        )
        if not sample.exists():
            self.skipTest("Local VGMIDI files not present.")
        score_sec = Score(str(sample)).to("second")
        expected_bpm = get_tempo_at(score_sec, 10.0)
        sliced = slice_score_window(score_sec, t_start=10.0, window_sec=10.0)
        self.assertIsNotNone(sliced)
        assert sliced is not None
        decoded_sec = decode_tokens(self.tokenizer, encode_score(self.tokenizer, sliced)).to("second")
        decoded_bpm_t0 = get_tempo_at(decoded_sec, 0.0)
        self.assertLessEqual(abs(decoded_bpm_t0 - expected_bpm), self.tempo_bin_tolerance)


if __name__ == "__main__":
    unittest.main()
