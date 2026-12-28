"""Waveform musical features (109-D) and frozen Million Song Dataset MusiCNN embeddings (400-D).

  python -m src.audio.features     # build data/cache/audio_features/{train,validation,test}.npz (resumable)
"""
import hashlib
import io
import json
import time
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.fft import rfft
from scipy.signal import correlate
from scipy.signal.windows import hann
from threadpoolctl import threadpool_limits

from src.preprocessing.audio_processing import load_audio
from src.audio.windows import manifest


WEIGHT_HASH = "49668ffe c47e52e9 4b96f459 30bb46a2 8a1368d4 bdfb5c05 378fa834 aca616e1".replace(" ", "")
from src.paths import AUDIO_FEATURES as CACHE, DEAM_AUDIO, MUSICNN as WEIGHTS


def spectrum(wave, size, hop):
    frames = np.lib.stride_tricks.sliding_window_view(wave, size)[::hop]
    return np.abs(rfft(frames * hann(size, sym=False).astype("float32"), axis=1))


@lru_cache
def transfer_bank():
    # Slaney's linear scale below 1 kHz and logarithmic scale above it.
    maximum = 15 + np.log(8) / (np.log(6.4) / 27)
    m = np.linspace(0, maximum, 98)
    edge = np.where(m < 15, m * (200 / 3), 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    f = np.fft.rfftfreq(512, 1/16000)
    lo, mid, hi = [v[:, None] for v in (edge[:-2], edge[1:-1], edge[2:])]
    triangle = np.maximum(0, np.minimum((f-lo)/(mid-lo), (hi-f)/(hi-mid)))
    return (triangle * 2 / (hi-lo)).astype("float32").T.copy()


def patches(wave):
    power = spectrum(np.pad(wave, 256), 512, 256) ** 2
    mel = np.log10(1 + 10000 * (power @ transfer_bank()))
    starts = np.linspace(0, len(mel)-187, 3).round().astype(int)
    return np.stack([mel[i:i+187] for i in starts]).astype("float32")


def transfer_session(path=WEIGHTS, force_cpu=False):
    import onnx
    import onnxruntime as ort
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != WEIGHT_HASH:
        raise ValueError("Unexpected MusiCNN weight checksum")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    providers = ["DmlExecutionProvider","CPUExecutionProvider"] if not force_cpu and "DmlExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    # Expose only the embedding branch. DirectML fusion on the original dual-output
    # graph can discard the intermediate which is also a named graph output.
    graph=onnx.utils.Extractor(onnx.load_from_string(raw)).extract_model(["melspectrogram"],["embeddings"])
    if providers[0]=="DmlExecutionProvider":
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(graph.SerializeToString(), sess_options=opts, providers=providers)


def embeddings(session, batch):
    blocks = np.concatenate(batch, axis=0)
    result = session.run(["embeddings"], {session.get_inputs()[0].name: blocks})[0].reshape(len(batch),3,200)
    return np.concatenate([result.mean(1), result.std(1)], axis=1)


def music_features(wave):
    mag = spectrum(wave, 4096, 512)
    f = np.fft.rfftfreq(4096, 1/16000)
    selected = (f > 55) & (f < 4200)
    pitch = np.rint(69 + 12*np.log2(f[selected] / 440)).astype(int) % 12
    peaks = (mag >= np.roll(mag, 1, axis=1)) & (mag > np.roll(mag,-1,axis=1))
    partials = (mag * peaks)[:, selected]
    chroma = np.stack([partials[:,pitch==k].sum(1) for k in range(12)], axis=1)
    chroma /= np.maximum(chroma.sum(1,keepdims=True),1e-7)
    profile = chroma.mean(0)
    templates = np.array([[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],
                          [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]])
    templates -= templates.mean(1,keepdims=True)
    templates /= np.linalg.norm(templates,axis=1,keepdims=True)
    key_scores = np.stack([np.roll(templates, k, axis=1) @ profile for k in range(12)])
    intervals = np.arange(12)
    angles = np.outer([7/6, 3/2, 2/3], np.pi*intervals)
    tonal = chroma @ np.vstack([np.cos(angles),np.sin(angles)]).T
    env = np.maximum(0,np.diff(np.log1p(mag),axis=0)).mean(1)
    centered = env-env.mean()
    ac = correlate(centered,centered,mode="full")[len(env)-1:]
    ac /= max(float(ac[0]),1e-8)
    # 9 to 37 hops span approximately 51Ã¢â‚¬â€œ208 beats per minute.
    peak = 9 + np.argmax(ac[9:38])
    contrasts = []
    for low, high in [(60,150),(150,300),(300,600),(600,1200),(1200,2500),(2500,5000),(5000,8000)]:
        band = mag[:,(f>=low)&(f<high)]
        sorted_band = np.sort(band,axis=1)
        n = max(1,band.shape[1]//5)
        contrast = np.log1p(sorted_band[:,-n:].mean(1)) - np.log1p(sorted_band[:,:n].mean(1))
        contrasts.extend([contrast.mean(),contrast.std()])
    return np.r_[profile,chroma.std(0),key_scores.ravel(),key_scores.max(0),
                 tonal.mean(0),tonal.std(0),contrasts,env.mean(),env.std(),
                 60*16000/(512*peak),ac[peak],ac[9:38]].astype("float32")


def prepare():
    from onnxruntime.capi.onnxruntime_pybind11_state import Fail, RuntimeException
    rows, _ = manifest()
    cache = CACHE
    cache.mkdir(exist_ok=True, parents=True)
    if all((cache/(name+".npz")).is_file() for name in ("train","validation")) and (cache/"extraction.json").is_file():
        return
    session = transfer_session(WEIGHTS)
    begin = time.perf_counter()
    print("Embedding providers",session.get_providers(),flush=True)
    with ZipFile(DEAM_AUDIO) as audio, threadpool_limits(limits=1, user_api="blas"):
        for split in ["train","validation"]:
            dest = cache/(split+".npz")
            if dest.exists():
                continue
            last = None
            subset=[r for r in rows if r["split"]==split]
            music, embeds, keys = [], [], []
            for pos in range(0,len(subset),128):
                block=subset[pos:pos+128]
                blockkeys=[r["feature"] for r in block]
                part=cache/f"{split}-{pos}.npz"
                if not part.exists():
                    raw, vectors, pending=[],[],[]
                    for i,row in enumerate(block):
                        if last!=row["source"]:
                            last=row["source"]
                            wave=load_audio(io.BytesIO(audio.read(last)),16000)
                        start=int(row["start_ms"])*16
                        clip=wave[start:start+160000]
                        raw.append(music_features(clip))
                        pending.append(patches(clip))
                        if len(pending)==4 or i==len(block)-1:
                            try:
                                vectors.extend(embeddings(session,pending))
                            except (Fail, RuntimeException, RuntimeError):
                                if session.get_providers()[0]=="CPUExecutionProvider":
                                    raise
                                session=transfer_session(WEIGHTS,force_cpu=True)
                                vectors.extend(embeddings(session,pending))
                            pending.clear()
                    tmp=part.with_suffix(".tmp.npz")
                    np.savez(tmp,keys=blockkeys,music=raw,embed=vectors)
                    tmp.replace(part)
                with np.load(part) as saved:
                    if saved["keys"].tolist()!=blockkeys:
                        raise ValueError("Checkpoint order mismatch")
                    music.extend(saved["music"])
                    embeds.extend(saved["embed"])
                    keys.extend(blockkeys)
                print(split,len(keys),round(time.perf_counter()-begin,1),"seconds",flush=True)
            partial = dest.with_suffix(".tmp.npz")
            np.savez(partial, keys=keys, music=music, embed=embeds)
            partial.replace(dest)
    (cache/"extraction.json").write_text(json.dumps(dict(seconds=time.perf_counter()-begin,providers=session.get_providers(),
        sha256=WEIGHT_HASH, source="https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.onnx"),indent=2))


if __name__ == "__main__":
    prepare()
