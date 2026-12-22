"""Download and verify all pretrained Week 2 candidate backbones and emotion heads.

Usage:
    python -m src.classifier.download_models
    python -m src.classifier.download_models --include-audit-models
    python -m src.classifier.download_models --no-verify
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.signal
import torch

if not hasattr(np, "float"):
    np.float = float
if not hasattr(scipy.signal, "hann") and hasattr(scipy.signal, "windows"):
    scipy.signal.hann = scipy.signal.windows.hann
if not hasattr(torch.nn.utils, "weight_norm"):
    torch.nn.utils.weight_norm = torch.nn.utils.parametrizations.weight_norm


class _PatchTorchLoadCompat:
    """Allow legacy PyTorch <2.6 checkpoints inside MERT-v1-95M under PyTorch 2.6+."""

    def __enter__(self):
        self._orig = torch.load

        def _patched(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return self._orig(*args, **kwargs)

        torch.load = _patched
        return self

    def __exit__(self, *exc):
        torch.load = self._orig


class _PatchSTFTCompat:
    """Compat wrapper for legacy torch.stft calls inside MAEST / PaSST."""

    def __enter__(self):
        self._orig = torch.stft

        def _compat_stft(*args, **kwargs):
            if kwargs.get("return_complex", None) is True:
                return self._orig(*args, **kwargs)
            kwargs["return_complex"] = True
            return torch.view_as_real(self._orig(*args, **kwargs))

        torch.stft = _compat_stft
        return self

    def __exit__(self, *exc):
        torch.stft = self._orig


def download_candidate_models(verify: bool = True, include_audit_models: bool = False) -> dict[str, str]:
    """Download Discogs-MAEST-10s, MERT-v1-95M, and CLAP2M-Emotion42 (plus optional audit models)."""
    from huggingface_hub import hf_hub_download
    from maest_infer import get_maest
    import maest_infer.layers as maest_layers
    from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    maest_layers.first_RUN = False
    summary: dict[str, str] = {}

    # 1. Discogs-MAEST-10s (327.8 MB)
    print("[1/3] Downloading Discogs-MAEST-10s (discogs-maest-10s-pw-129e)...")
    maest = get_maest("discogs-maest-10s-pw-129e")
    maest.init_melspectrogram()
    maest.eval()
    if verify:
        with torch.inference_mode(), _PatchSTFTCompat():
            _, emb = maest(torch.zeros((1, 160000), dtype=torch.float32), transformer_block=6)
        assert tuple(emb.shape) == (1, 2304), f"Unexpected MAEST emb shape: {emb.shape}"
    maest_ckpt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "discogs-maest-10s-pw-129e-swa.ckpt"
    summary["Discogs-MAEST-10s"] = f"{maest_ckpt.stat().st_size / (1024**2):.1f} MB" if maest_ckpt.exists() else "cached"
    del maest

    # 2. MERT-v1-95M (360.1 MB)
    print("[2/3] Downloading MERT-v1-95M (m-a-p/MERT-v1-95M)...")
    mert_id = "m-a-p/MERT-v1-95M"
    mert_fe = Wav2Vec2FeatureExtractor.from_pretrained(mert_id, trust_remote_code=True)
    mert_cfg = AutoConfig.from_pretrained(mert_id, trust_remote_code=True)
    if not hasattr(mert_cfg, "conv_pos_batch_norm"):
        mert_cfg.conv_pos_batch_norm = False
    with _PatchTorchLoadCompat():
        mert = AutoModel.from_pretrained(mert_id, config=mert_cfg, trust_remote_code=True).eval()
    mert.config.mask_time_prob = 0.0
    mert.config.mask_feature_prob = 0.0
    if verify:
        inp = mert_fe([np.zeros(24000, dtype=np.float32)], sampling_rate=24000, return_tensors="pt", padding=True).input_values
        with torch.inference_mode():
            out = mert(inp, output_hidden_states=True)
        assert len(out.hidden_states) == 13
    mert_bin = Path(hf_hub_download(mert_id, "pytorch_model.bin", local_files_only=True))
    summary["MERT-v1-95M"] = f"{mert_bin.stat().st_size / (1024**2):.1f} MB"
    del mert

    # 3. LAION CLAP2M-Emotion42 (582.8 MB backbone + 7.0 MB 42 emotion heads)
    print("[3/3] Downloading LAION CLAP2M-Emotion42 (laion/clap2m-music-emotion40-arousal-valence)...")
    inf_file = Path(hf_hub_download("laion/clap2m-music-emotion40-arousal-valence", "inference.py"))
    if str(inf_file.parent) not in sys.path:
        sys.path.insert(0, str(inf_file.parent))
    from inference import CLAP2MMusicEmotion42

    clap2m = CLAP2MMusicEmotion42(device="cpu", dtype=torch.float32)
    if verify:
        emb = clap2m.encode_windows([torch.zeros(320000, dtype=torch.float32)])
        raw42, _ = clap2m.predict_from_embeddings(emb)
        assert raw42.shape == (1, 42), f"Unexpected CLAP2M shape: {raw42.shape}"
    clap_st = Path(hf_hub_download("laion/clap2-medium-audioxl-s1B", "open_clip_model.safetensors", local_files_only=True))
    clap_hd = Path(hf_hub_download("laion/clap2m-music-emotion40-arousal-valence", "clap2m_emotion42_stacked_bf16.pt", local_files_only=True))
    summary["CLAP2M-Emotion42"] = f"{(clap_st.stat().st_size + clap_hd.stat().st_size) / (1024**2):.1f} MB"
    del clap2m

    # Optional: models used only during raw dataset vocal/lyric filtering
    if include_audit_models:
        print("[Optional] Downloading non-vocal audit models (PaSST, EfficientAT mn10_as, HDEMUCS, Whisper-base)...")
        import torchaudio
        from hear21passt.base import get_basic_model
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        with contextlib.redirect_stdout(io.StringIO()), _PatchSTFTCompat():
            _ = get_basic_model(mode="logits")
        _ = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB.get_model()
        _ = AutoProcessor.from_pretrained("openai/whisper-base")
        _ = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base")

        eat_repo = Path.home() / ".cache" / "emo_music_nonvocal_v1" / "EfficientAT"
        if not eat_repo.exists():
            eat_repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/fschmid56/EfficientAT.git", str(eat_repo)], check=True)
        summary["AuditModels"] = "PaSST + EfficientAT + HDEMUCS + Whisper-base cached"

    print("\nDownloaded & verified Week 2 models:")
    for k, v in summary.items():
        print(f"  - {k:20s}: {v}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Week 2 candidate models.")
    parser.add_argument("--no-verify", action="store_true", help="Skip 1-clip tensor smoke checks after download.")
    parser.add_argument("--include-audit-models", action="store_true", help="Also download PaSST, EfficientAT, HDEMUCS, Whisper-base.")
    args = parser.parse_args()
    download_candidate_models(verify=not args.no_verify, include_audit_models=args.include_audit_models)


if __name__ == "__main__":
    main()
