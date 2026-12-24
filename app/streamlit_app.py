"""Thin Streamlit frontend (Walking Skeleton, UI-only presentation layer)."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import librosa.display
import matplotlib.pyplot as plt
import streamlit as st

from src.api.pipeline import inspect_uploaded_audio, run_walking_skeleton_roundtrip


st.set_page_config(page_title="Emotion Music AI — Walking Skeleton", layout="centered")
st.title("Emotionally Classified Music AI")
st.caption("Thin UI over src/api/pipeline.py — Walking Skeleton for Streamlit Community Cloud.")

tab_gen, tab_cls = st.tabs(["1. MIDI -> REMI -> FluidSynth", "2. MP3/WAV Decode & Log-Mel"])

with tab_gen:
    bpm = st.slider("Demo Tempo (BPM)", min_value=60, max_value=180, value=132, step=4)
    if st.button("Run MIDI -> Token -> WAV Round-Trip"):
        with st.spinner("Tokenizing and synthesizing..."):
            res = run_walking_skeleton_roundtrip(bpm=float(bpm))
        st.success(f"Tokens: {res['token_count']} | Duration: {res['duration_sec']}s")
        st.download_button("Download MIDI", res["midi_bytes"], file_name="skeleton.mid")
        if res["wav_bytes"] is not None:
            st.audio(res["wav_bytes"], format="audio/wav")
            st.download_button("Download WAV", res["wav_bytes"], file_name="skeleton.wav")
            decoded = inspect_uploaded_audio(res["wav_bytes"], suffix=".wav")
            st.info(
                f"Synthesized WAV decode verified: {decoded['raw_duration_sec']}s "
                f"@ {decoded['sample_rate']} Hz, RMS={decoded['raw_rms']:.4f}"
            )
        else:
            st.warning(f"FluidSynth unavailable locally: {res['synth_error']}")
        gc.collect()

with tab_cls:
    uploaded = st.file_uploader("Upload a short .mp3 or .wav clip", type=["mp3", "wav"])
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower() or ".wav"
        with st.spinner("Decoding audio and extracting Log-Mel..."):
            info = inspect_uploaded_audio(uploaded.read(), suffix=suffix)
        if info["is_silent"]:
            st.warning(f"Clip appears near-silent (RMS={info['raw_rms']:.6f}); left unamplified.")
        st.write(
            f"SR: {info['sample_rate']} Hz | Raw Duration: {info['raw_duration_sec']}s | "
            f"RMS: {info['raw_rms']:.4f} | Log-Mel Shape: {info['mel_shape']}"
        )
        fig, ax = plt.subplots(figsize=(8, 3))
        librosa.display.specshow(info["mel"], sr=info["sample_rate"], x_axis="time", y_axis="mel", ax=ax)
        ax.set_title("Log-Mel Spectrogram")
        st.pyplot(fig)
        plt.close(fig)
        gc.collect()
