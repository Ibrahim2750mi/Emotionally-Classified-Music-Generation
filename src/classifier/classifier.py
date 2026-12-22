"""App-ready inference wrapper for the Week 2 non-vocal emotion classifier (Decoupled MoE & MAEST-Only MoE).

Designed so the Week 4 web app (Hugging Face Spaces / Streamlit) can load one exported
checkpoint bundle and predict Valence, Arousal, and Russell Quadrant (with optional Neutral center zone)
from any 10s audio upload via a single `predict_audio()` call.
"""
from __future__ import annotations

import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F

if not hasattr(np, "float"):
    np.float = float
if not hasattr(scipy.signal, "hann") and hasattr(scipy.signal, "windows"):
    scipy.signal.hann = scipy.signal.windows.hann
if not hasattr(torch.nn.utils, "weight_norm"):
    torch.nn.utils.weight_norm = torch.nn.utils.parametrizations.weight_norm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import extract_spectrograms as ext

QUADRANT_LABELS = [
    "Q1_Happy_Excited",
    "Q2_Angry_Tense",
    "Q3_Sad_Melancholic",
    "Q4_Calm_Peaceful",
]


class _PatchTorchLoadCompat:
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


@dataclass
class ClassifierPrediction:
    """Structured emotion prediction returned to downstream UI / generator conditioning."""

    valence: float
    arousal: float
    quadrant: str
    display_label: str
    is_neutral: bool
    p_music: float
    domain: str
    latency_sec: float
    mode: str


def va_to_quadrant(valence: float, arousal: float, threshold: float = 0.0) -> str:
    """Map continuous (valence, arousal) coordinates onto Russell's 4 emotion quadrants."""
    if valence >= threshold and arousal >= threshold:
        return "Q1_Happy_Excited"
    if valence < threshold and arousal >= threshold:
        return "Q2_Angry_Tense"
    if valence < threshold and arousal < threshold:
        return "Q3_Sad_Melancholic"
    return "Q4_Calm_Peaceful"


def va_to_display_label(
    valence: float,
    arousal: float,
    threshold: float = 0.0,
    neutral_radius: float = 0.12,
) -> tuple[str, bool]:
    """Return UI-friendly emotion label with an optional center Neutral zone around (0, 0)."""
    if float(np.hypot(valence, arousal)) < neutral_radius:
        return "Neutral / Balanced", True
    return va_to_quadrant(valence, arousal, threshold=threshold), False


def extract_dsp_33(y22: np.ndarray, sr: int = 22050) -> np.ndarray:
    """Extract 33-d Music-Theory & Acoustic DSP features (Chroma-12, Tonnetz-6, RMS-2, Spectral-11, ZCR-2)."""
    stft_mag = np.abs(librosa.stft(y22, n_fft=2048, hop_length=512))
    chroma = librosa.feature.chroma_stft(S=stft_mag, sr=sr)
    tonnetz = librosa.feature.tonnetz(chroma=chroma)
    rms = librosa.feature.rms(S=stft_mag)
    cent = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)
    bw = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft_mag, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=y22, frame_length=2048, hop_length=512)
    vec = np.concatenate([
        chroma.mean(axis=1),
        tonnetz.mean(axis=1),
        [rms.mean(), rms.std()],
        [cent.mean(), cent.std()],
        [bw.mean(), bw.std()],
        contrast.mean(axis=1),
        [zcr.mean(), zcr.std()],
    ]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


# --- Trainable Head & Specialist Architectures (matching Week 2 Notebook Sections 3-4) ---

class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int = 768, attn_hidden: int = 128):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, attn_hidden), nn.Tanh(), nn.Linear(attn_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=1)
        mean = torch.sum(w * x, dim=1)
        var = torch.sum(w * (x - mean.unsqueeze(1)).pow(2), dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1)


class MERTAttentiveDSPHead(nn.Module):
    def __init__(self, dsp_dim: int = 33, hidden: int = 256, out_dim: int = 1, drop: float = 0.35):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(13))
        self.pool = AttentiveStatsPool(768, 128)
        self.audio_norm = nn.LayerNorm(1536)
        self.dsp_branch = nn.Sequential(nn.LayerNorm(dsp_dim), nn.Linear(dsp_dim, 64), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(1536 + 64, hidden),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, seq25_all13: torch.Tensor, dsp: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.layer_logits, dim=0).view(1, 13, 1, 1)
        mixed = torch.sum(seq25_all13 * w, dim=1)
        emb = self.audio_norm(self.pool(mixed))
        return self.head(torch.cat([emb, self.dsp_branch(dsp)], dim=-1))


class MAESTMultiBlockHead(nn.Module):
    def __init__(self, n_blocks: int = 4, hidden: int = 256, out_dim: int = 1, drop: float = 0.35):
        super().__init__()
        self.block_logits = nn.Parameter(torch.zeros(n_blocks))
        self.head = nn.Sequential(
            nn.LayerNorm(2304),
            nn.Dropout(drop),
            nn.Linear(2304, hidden),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, mb_feats: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.block_logits, dim=0).view(1, -1, 1)
        return self.head(torch.sum(mb_feats * w, dim=1))


class MAESTBlock6Finetune(nn.Module):
    def __init__(self, clean_blocks_5_6: nn.ModuleList, s1_mb_head: MAESTMultiBlockHead):
        super().__init__()
        self.blocks_5_6 = copy.deepcopy(clean_blocks_5_6)
        self.mb_head = copy.deepcopy(s1_mb_head)

    def forward(self, mb_frozen_0_2_3: torch.Tensor, b4_tokens: torch.Tensor) -> torch.Tensor:
        x = self.blocks_5_6[1](self.blocks_5_6[0](b4_tokens))
        b6_live = torch.cat([x[:, 0, :], x[:, 1, :], x[:, 2:, :].mean(dim=1)], dim=1).float()
        all_mb = torch.stack(
            [mb_frozen_0_2_3[:, 0].float(), b6_live, mb_frozen_0_2_3[:, 1].float(), mb_frozen_0_2_3[:, 2].float()],
            dim=1,
        )
        return self.mb_head(all_mb)


class CLAP2MEmotionExpert(nn.Module):
    def __init__(self, out_dim: int = 1, hidden: int = 256, drop: float = 0.35):
        super().__init__()
        self.emb_branch = nn.Sequential(nn.LayerNorm(640), nn.Dropout(0.25), nn.Linear(640, 192), nn.GELU())
        self.emo_branch = nn.Sequential(nn.LayerNorm(42), nn.Dropout(0.20), nn.Linear(42, 64), nn.GELU())
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(drop),
            nn.Linear(256, hidden),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, c_emb: torch.Tensor, c_z42: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.emb_branch(c_emb), self.emo_branch(c_z42)], dim=-1))


class GatedMusicFusionExpert(nn.Module):
    def __init__(self, out_dim: int = 1, drop: float = 0.40):
        super().__init__()
        self.maest_w = nn.Parameter(torch.zeros(4))
        self.maest_proj = nn.Sequential(nn.LayerNorm(2304), nn.Dropout(0.30), nn.Linear(2304, 192), nn.GELU())
        self.clap_proj = nn.Sequential(nn.LayerNorm(682), nn.Dropout(0.25), nn.Linear(682, 160), nn.GELU())
        self.mert_w = nn.Parameter(torch.zeros(13))
        self.mert_pool = AttentiveStatsPool(768, 128)
        self.mert_proj = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.30), nn.Linear(1536, 160), nn.GELU())
        self.dsp_proj = nn.Sequential(nn.LayerNorm(33), nn.Linear(33, 48), nn.GELU(), nn.Dropout(0.15))

        tot_dim = 192 + 160 + 160 + 48
        self.gate = nn.Sequential(nn.Linear(tot_dim, tot_dim), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.LayerNorm(tot_dim),
            nn.Dropout(drop),
            nn.Linear(tot_dim, 192),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(192, out_dim),
        )

    def forward(self, maest_mb: torch.Tensor, clap_feat: torch.Tensor, mert_seq25: torch.Tensor, dsp: torch.Tensor) -> torch.Tensor:
        m_emb = self.maest_proj(torch.sum(maest_mb * torch.softmax(self.maest_w, dim=0).view(1, 4, 1), dim=1))
        c_emb = self.clap_proj(clap_feat)
        r_mix = torch.sum(mert_seq25 * torch.softmax(self.mert_w, dim=0).view(1, 13, 1, 1), dim=1)
        r_emb = self.mert_proj(self.mert_pool(r_mix))
        d_emb = self.dsp_proj(dsp)
        cat = torch.cat([m_emb, c_emb, r_emb, d_emb], dim=-1)
        return self.head(cat * self.gate(cat))


class EmotionClassifier:
    """Unified app loader supporting `decoupled_moe` (3 backbones) and `maest_only` (1 backbone)."""

    def __init__(
        self,
        bundle: dict,
        mode: Literal["decoupled_moe", "maest_only"] = "decoupled_moe",
        device: str | torch.device = "cpu",
        neutral_radius: float = 0.12,
        routing_mode: Literal["hard", "soft"] = "hard",
    ) -> None:
        self.bundle = bundle
        self.mode = mode
        self.device = torch.device(device)
        self.neutral_radius = float(neutral_radius)
        self.routing_mode = routing_mode
        self._load_backbones()

    def _load_backbones(self) -> None:
        from maest_infer import get_maest
        import maest_infer.layers as maest_layers

        maest_layers.first_RUN = False
        self.maest = get_maest("discogs-maest-10s-pw-129e")
        self.maest.init_melspectrogram()
        self.maest = self.maest.to(self.device).eval()

        self.mert = self.mert_fe = self.clap2m = None
        if self.mode == "decoupled_moe":
            from huggingface_hub import hf_hub_download
            from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

            self.mert_fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
            mcfg = AutoConfig.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
            if not hasattr(mcfg, "conv_pos_batch_norm"):
                mcfg.conv_pos_batch_norm = False
            with _PatchTorchLoadCompat():
                try:
                    self.mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", config=mcfg, trust_remote_code=True, local_files_only=True).to(self.device).eval()
                except Exception:
                    self.mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", config=mcfg, trust_remote_code=True).to(self.device).eval()
            self.mert.config.mask_time_prob = 0.0
            self.mert.config.mask_feature_prob = 0.0

            inf_p = Path(hf_hub_download("laion/clap2m-music-emotion40-arousal-valence", "inference.py"))
            if str(inf_p.parent) not in sys.path:
                sys.path.insert(0, str(inf_p.parent))
            from inference import CLAP2MMusicEmotion42

            c_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.clap2m = CLAP2MMusicEmotion42(device=self.device, dtype=c_dtype)

        # Instantiate trained expert heads & scalers from bundle
        self.router = self.bundle["audio_router"]
        self.maest_scaler_all = self.bundle["maest_scaler_all"]
        self.dsp_scaler_mus = self.bundle.get("dsp_scaler_mus")
        self.clap_emb_scaler_mus = self.bundle.get("clap_emb_scaler_mus")
        self.clap_z_scaler_mus = self.bundle.get("clap_z_scaler_mus")
        self.music_stacker = self.bundle.get("music_stacker", {})
        self.heads = {}

        clean_b5_6 = self.maest.blocks[5:7]
        for tgt in ("Valence", "Arousal"):
            sc_head = MAESTMultiBlockHead(4, 256, 1)
            sc_head.load_state_dict(self.bundle["states"][("Expert_Soundscapes_MAEST_MB", tgt)])
            self.heads[("Expert_Soundscapes_MAEST_MB", tgt)] = sc_head.to(self.device).eval()

            ft_head = MAESTBlock6Finetune(clean_b5_6, MAESTMultiBlockHead(4, 256, 1))
            ft_head.load_state_dict(self.bundle["states"][("Expert_Music_MAEST_FT", tgt)])
            self.heads[("Expert_Music_MAEST_FT", tgt)] = ft_head.to(self.device).eval()

            if self.mode == "decoupled_moe":
                cl_head = CLAP2MEmotionExpert(1)
                cl_head.load_state_dict(self.bundle["states"][("Expert_Music_CLAP2M_42", tgt)])
                self.heads[("Expert_Music_CLAP2M_42", tgt)] = cl_head.to(self.device).eval()

                me_head = MERTAttentiveDSPHead(33, 256, 1)
                me_head.load_state_dict(self.bundle["states"][("Expert_Music_MERT_DSP", tgt)])
                self.heads[("Expert_Music_MERT_DSP", tgt)] = me_head.to(self.device).eval()

                fu_head = GatedMusicFusionExpert(1)
                fu_head.load_state_dict(self.bundle["states"][("Expert_Music_Fusion", tgt)])
                self.heads[("Expert_Music_Fusion", tgt)] = fu_head.to(self.device).eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        mode: Literal["decoupled_moe", "maest_only"] = "decoupled_moe",
        device: str | torch.device = "cpu",
        neutral_radius: float = 0.12,
        routing_mode: Literal["hard", "soft"] = "hard",
    ) -> "EmotionClassifier":
        """Load an exported Week 2 checkpoint bundle (`torch.save` artifact)."""
        with _PatchTorchLoadCompat():
            bundle = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        return cls(bundle=bundle, mode=mode, device=device, neutral_radius=neutral_radius, routing_mode=routing_mode)

    @staticmethod
    def save_bundle(
        out_path: str | Path,
        sec4_store: dict,
        audio_router,
        maest_scaler_all,
        dsp_scaler_mus,
        clap_emb_scaler_mus,
        clap_z_scaler_mus,
        music_stacker_valence,
        music_stacker_arousal,
    ) -> Path:
        """Export trained Section 4 state_dicts, scalers, router, and stackers for the Week 4 app."""
        keys = [
            "Expert_Soundscapes_MAEST_MB",
            "Expert_Music_MAEST_FT",
            "Expert_Music_CLAP2M_42",
            "Expert_Music_MERT_DSP",
            "Expert_Music_Fusion",
        ]
        states = {(k, t): sec4_store[(k, t)]["best_state"] for k in keys for t in ("Valence", "Arousal")}
        payload = {
            "states": states,
            "audio_router": audio_router,
            "maest_scaler_all": maest_scaler_all,
            "dsp_scaler_mus": dsp_scaler_mus,
            "clap_emb_scaler_mus": clap_emb_scaler_mus,
            "clap_z_scaler_mus": clap_z_scaler_mus,
            "music_stacker": {"Valence": music_stacker_valence, "Arousal": music_stacker_arousal},
        }
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)
        return p

    @torch.inference_mode()
    def predict_audio(self, audio_path: str | Path, start_sec: float = 0.0, target_sec: float = 10.0) -> ClassifierPrediction:
        """Predict continuous Valence, Arousal, and Russell Quadrant from a 10s audio clip."""
        t0 = time.perf_counter()
        ap = Path(audio_path)

        if self.mode == "maest_only":
            y16 = ext.load_audio_segment(ap, sr=16000, start_sec=start_sec, target_sec=target_sec)
            y22 = y24 = y32 = None
        else:
            y32 = ext.load_audio_segment(ap, sr=32000, start_sec=start_sec, target_sec=target_sec)
            y24 = librosa.resample(y32, orig_sr=32000, target_sr=24000)
            y22 = librosa.resample(y32, orig_sr=32000, target_sr=22050)
            y16 = librosa.resample(y32, orig_sr=32000, target_sr=16000)

        # 1. MAEST blocks 0..10 + b4_tokens + block-6 embedding for Audio Router
        t16 = torch.from_numpy(y16[:160000].astype(np.float32)).unsqueeze(0).to(self.device)
        with _PatchSTFTCompat():
            mel = self.maest.melspectrogram(t16).unsqueeze(1)
        feat = self.maest.patch_embed(mel)
        b_d, _, f_d, t_d = feat.shape
        feat = feat + self.maest.time_new_pos_embed[:, :, :, :t_d] + self.maest.freq_new_pos_embed[:, :, :f_d, :]
        tok = feat.flatten(2).transpose(1, 2)
        cls_t = self.maest.cls_token.expand(b_d, -1, -1) + self.maest.new_pos_embed[:, :1, :]
        dist_t = self.maest.dist_token.expand(b_d, -1, -1) + self.maest.new_pos_embed[:, 1:, :]
        seq = self.maest.pos_drop(torch.cat((cls_t, dist_t, tok), dim=1))

        mb_dict = {}
        b4_tok = None
        for bi, blk in enumerate(self.maest.blocks):
            seq = blk(seq)
            if bi in (4, 6, 8, 10):
                mb_dict[bi] = torch.cat([seq[:, 0, :], seq[:, 1, :], seq[:, 2:, :].mean(dim=1)], dim=1)
            if bi == 4:
                b4_tok = seq.clone()
            if bi == 10:
                break

        maest_mb = torch.stack([mb_dict[k] for k in (4, 6, 8, 10)], dim=1).float()
        maest_mb_frozen3 = maest_mb[:, [0, 2, 3], :]
        b6_np = mb_dict[6].float().cpu().numpy()
        p_music = float(self.router.predict_proba(self.maest_scaler_all.transform(b6_np))[:, 1][0])

        # 2. Optional MERT + CLAP2M + 33-d DSP for Full Decoupled_MoE
        if self.mode == "decoupled_moe":
            dsp_raw = extract_dsp_33(y22, sr=22050)[None, :]
            dsp_t = torch.from_numpy(self.dsp_scaler_mus.transform(dsp_raw).astype(np.float32)).to(self.device)

            m_inp = self.mert_fe([y24[:240000].astype(np.float32)], sampling_rate=24000, return_tensors="pt", padding=True).input_values.to(self.device)
            hs = torch.stack(self.mert(m_inp, output_hidden_states=True).hidden_states, dim=1).float()
            bc, lc, tc, dc = hs.shape
            mert_seq25 = F.adaptive_avg_pool1d(hs.reshape(bc * lc, tc, dc).transpose(1, 2), 25).transpose(1, 2).reshape(bc, lc, 25, dc)

            c_emb_t = self.clap2m.encode_windows([torch.from_numpy(y32[:320000].astype(np.float32))])
            _, c_z = self.clap2m.predict_from_embeddings(c_emb_t)
            c_emb_sc = torch.from_numpy(self.clap_emb_scaler_mus.transform(c_emb_t.cpu().numpy()).astype(np.float32)).to(self.device)
            c_z_sc = torch.from_numpy(self.clap_z_scaler_mus.transform(c_z).astype(np.float32)).to(self.device)
            c_cat = torch.cat([c_emb_sc, c_z_sc], dim=-1)

        # 3. Domain experts + Audio-Routed prediction
        coords = {}
        for tgt in ("Valence", "Arousal"):
            sc_val = float(self.heads[("Expert_Soundscapes_MAEST_MB", tgt)](maest_mb).item())
            if self.mode == "maest_only":
                mus_val = float(self.heads[("Expert_Music_MAEST_FT", tgt)](maest_mb_frozen3, b4_tok.float()).item())
            else:
                p_maest_ft = float(self.heads[("Expert_Music_MAEST_FT", tgt)](maest_mb_frozen3, b4_tok.float()).item())
                p_clap = float(self.heads[("Expert_Music_CLAP2M_42", tgt)](c_emb_sc, c_z_sc).item())
                p_mert = float(self.heads[("Expert_Music_MERT_DSP", tgt)](mert_seq25, dsp_t).item())
                p_fus = float(self.heads[("Expert_Music_Fusion", tgt)](maest_mb, c_cat, mert_seq25, dsp_t).item())
                x_stack = np.array([[sc_val, p_clap, p_maest_ft, p_mert, p_fus]], dtype=np.float32)
                mus_val = float(self.music_stacker[tgt].predict(x_stack)[0])

            if self.routing_mode == "hard":
                coords[tgt] = mus_val if p_music >= 0.5 else sc_val
            else:
                coords[tgt] = p_music * mus_val + (1.0 - p_music) * sc_val

        val, aro = float(np.clip(coords["Valence"], -1.0, 1.0)), float(np.clip(coords["Arousal"], -1.0, 1.0))
        quad = va_to_quadrant(val, aro)
        disp, is_neu = va_to_display_label(val, aro, neutral_radius=self.neutral_radius)
        return ClassifierPrediction(
            valence=val,
            arousal=aro,
            quadrant=quad,
            display_label=disp,
            is_neutral=is_neu,
            p_music=p_music,
            domain="Instrumental_Music" if p_music >= 0.5 else "Soundscape",
            latency_sec=round(time.perf_counter() - t0, 3),
            mode=self.mode,
        )
