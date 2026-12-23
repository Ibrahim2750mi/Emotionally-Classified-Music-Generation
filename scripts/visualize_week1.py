"""Reproduce figures from cached windows and original training recordings."""
import argparse,csv,io,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
from src.paths import DATA,RAW,PREPARED
from src.preprocessing.audio_processing import load_audio
from src.preprocessing.feature_extraction import stft_power,log_mel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--out",type=Path,default=Path("docs/figures/week1"))
    args=p.parse_args()
    manifest=args.manifest or PREPARED/"deam.csv"
    with manifest.open() as f: rows=list(csv.DictReader(f))
    cfg=json.loads((DATA/"splits/preprocessing_summary.json" if (DATA/"splits/preprocessing_summary.json").exists() else PREPARED/"summary.json").read_text())["config"]
    dev=[r for r in rows if r["split"]=="train"]
    va=np.array([[float(r["valence"]),float(r["arousal"])] for r in dev])
    label=np.where(va[:,1]>=0,np.where(va[:,0]>=0,0,1),np.where(va[:,0]>=0,3,2))
    selections=[]
    for mask in [va[:,1]>0,(va[:,0]>0)&(va[:,1]<0)]:
        ix=np.where(mask)[0]; center=np.median(va[ix],axis=0)
        chosen=min(ix,key=lambda i:(float(np.sum((va[i]-center)**2)),dev[i]["feature"]))
        selections.append(dev[chosen])
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    with ZipFile(RAW/"DEAM_audio.zip") as audio:
        durations=[sf.info(io.BytesIO(audio.read(name))).duration for name in sorted({r["source"] for r in dev})]
        fig,ax=plt.subplots(1,3,figsize=(12,3.4),layout="constrained")
        ax[0].bar(["Happy","Angry","Sad","Calm"],np.bincount(label,minlength=4),color="#267e83")
        ax[0].set(ylabel="Training windows",title="Quadrants")
        ax[1].hexbin(*va.T,gridsize=24,mincnt=1,cmap="viridis")
        ax[1].set(xlabel="Valence",ylabel="Arousal",title="Training labels",xlim=(-1,1),ylim=(-1,1))
        ax[2].hist(durations,bins=25,color="#267e83");ax[2].set(xlabel="Seconds",ylabel="Training recordings",title="Recording duration")
        fig.savefig(args.out/"distribution.png",dpi=170);plt.close(fig)
        fig,axes=plt.subplots(3,2,figsize=(11,8),layout="constrained")
        spectra=[]
        for col,row in enumerate(selections):
            wave=load_audio(io.BytesIO(audio.read(row["source"])),cfg["sample_rate"])
            start=int(row["start_ms"])*cfg["sample_rate"]//1000
            clip=wave[start:start+cfg["sample_rate"]*10]
            power=10*np.log10(np.maximum(stft_power(clip,cfg["n_fft"],cfg["hop_length"]),1e-10))
            mel=log_mel(clip,cfg)
            spectra.append((power,mel))
            axes[0,col].plot(np.arange(len(clip))/cfg["sample_rate"],clip,lw=.4,color="#267e83")
            axes[0,col].set(title=("High arousal" if col==0 else "Calm quadrant")+f" · V={float(row['valence']):+.3f}, A={float(row['arousal']):+.3f}",ylabel="Amplitude",ylim=(-1,1))
        for rowidx in [1,2]:
            low=min(s[rowidx-1].min() for s in spectra);high=max(s[rowidx-1].max() for s in spectra)
            for col in range(2):
                img=axes[rowidx,col].imshow(spectra[col][rowidx-1],origin="lower",aspect="auto",extent=[.024,9.976,0,8000 if rowidx==1 else 64],vmin=low,vmax=high,cmap="magma")
                axes[rowidx,col].set(xlabel="Window time (s)",ylabel="Frequency (Hz)" if rowidx==1 else "Mel band")
            fig.colorbar(img,ax=list(axes[rowidx]),label="Power (dB relative to unit power)")
        fig.savefig(args.out/"arousal_comparison.png",dpi=170);plt.close(fig)
    (args.out/"examples.json").write_text(json.dumps(dict(selection="Nearest to coordinate-wise median within positive-arousal training windows and positive-valence negative-arousal training windows; squared distance, feature-key tie break.",examples=selections,training_windows=len(dev),training_songs=len(durations)),indent=2))
if __name__=="__main__": main()
