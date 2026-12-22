"""DEAM quadrant classifier selection (Module 2.2): nested song-grouped comparison of B0 and B3.

B0 = class-weighted CatBoost on the musical view (309-D) averaged with CatBoost on the 709-D fusion view;
B3 = the challenger with tuned weighting/prior adjustment. ``run`` reproduces the out-of-fold comparison
into data/cache/training/classifier_selection; the frozen selection stays in
results/model_selection/audio_b0_selection.json. ``final`` is the one-time historical test refit and is
locked once results/final_evaluation/deam/b0_development_refit/historical_results.json exists.
"""
import argparse
import importlib.metadata as md
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.audio.labels import LABELS, quadrants
from src.audio.dataset import (AUDIT, FOLD_LEAKAGE, SELECTION_FILE, audit, digest, make_folds, partition_rows,
                               read_features, save_json)
from src.paths import DEAM_FINAL, DEAM_FOLDS, TRAINING

REPRODUCTION = TRAINING / "classifier_selection"
REFIT = DEAM_FINAL / "b0_development_refit"

TAUS=(0,.25,.5,.75,1.)
ALPHAS=(0,.5,1.)
BASE="B0"
CHALLENGER="B3"


def weights(y,songs,weighted,alpha):
    counts=np.bincount(y,minlength=4)
    if min(counts)==0: raise ValueError("Training partition missing a class")
    _,idx,num=np.unique(songs,return_inverse=True,return_counts=True)
    w=num[idx].astype(float)**(-alpha)
    return w/w.mean(),counts/counts.sum()


def adjust(p,prior,tau):
    logits=np.log(np.maximum(p,1e-8))-tau*np.log(prior)
    exp=np.exp(logits-logits.max(1,keepdims=True))
    return exp/exp.sum(1,keepdims=True)


def estimator(kind):
    if kind=="log":
        return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=650))
    return CatBoostClassifier(iterations=350,depth=5,learning_rate=.07,l2_leaf_reg=5,thread_count=4,
                              random_seed=42,verbose=False,allow_writing_files=False)


def regressor(dim):
    return make_pipeline(StandardScaler(),Nystroem(kernel="rbf",gamma=.5/dim,n_components=400,random_state=42),Ridge(alpha=1))


def probabilities(model,x):
    order=np.argsort(model.classes_)
    if list(np.asarray(model.classes_)[order])!=list(range(4)): raise ValueError("Missing class")
    p=model.predict_proba(x)[:,order]
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1): raise ValueError("Invalid probabilities")
    return p


def scores(cm):
    diag=cm.diagonal()
    pr=diag/np.maximum(cm.sum(0),1e-15)
    rec=diag/np.maximum(cm.sum(1),1e-15)
    f=2*pr*rec/np.maximum(pr+rec,1e-15)
    out=dict(macro_f1=f.mean(),balanced_accuracy=rec.mean(),worst_recall=rec.min(),
             recall_gap=rec.max()-rec.min(),accuracy=diag.sum()/cm.sum())
    for n,a in (("precision",pr),("recall",rec),("f1",f)):
        out.update({f"{k}_{n}":v for k,v in zip(LABELS,a)})
    return out


def metric(y,p,w=None):
    return scores(confusion_matrix(y,p.argmax(1),labels=range(4),sample_weight=w))


def fit_clf(x,y,songs,kind,cw,alpha):
    model=estimator(kind)
    w,prior=weights(y,songs,cw,alpha)
    if cw:
        factors=np.sqrt(1/(4*prior))
        if kind=="log": model.set_params(logisticregression__class_weight=dict(enumerate(factors)))
        else: model.set_params(class_weights=factors.tolist())
    opt={"logisticregression__sample_weight":w} if kind=="log" else {"sample_weight":w}
    model.fit(x,y,**opt)
    return model,prior


class Study:
    def __init__(self,frame,x,folder):
        self.frame,self.x,self.folder=frame,x,folder
        self.y=quadrants(frame[["valence","arousal"]].to_numpy())
        self.songs=frame.song.to_numpy()
        folder.mkdir(parents=True,exist_ok=True)
        self.screen=[]

    def prob(self,a,b,kind,cw,alpha):
        token=digest(a.tobytes()+b"|"+b.tobytes())[:24]
        file=self.folder/f"{kind}-{int(cw)}-{alpha:g}-{token}.npz"
        if not file.exists():
            x=self.x[:,:309] if kind=="musical" else self.x
            model,prior=fit_clf(x[a],self.y[a],self.songs[a],kind,cw,alpha)
            tmp=file.with_suffix(".tmp.npz")
            np.savez(tmp,p=probabilities(model,x[b]),prior=prior)
            tmp.replace(file)
        with np.load(file) as z:
            p,prior=z["p"],z["prior"]
            if (p.shape!=(len(b),4) or not np.isfinite(p).all() or (p<0).any()
                    or not np.allclose(p.sum(1),1) or not np.allclose(prior,np.bincount(self.y[a],minlength=4)/len(a))):
                raise ValueError(f"Invalid cached probabilities or prior: {file}")
            return p,prior

    def tune(self,a,outer):
        # All six screening families and all tau values see identical inner folds.
        folds=make_folds(self.frame.iloc[a],3)
        def sweep(kind,cw,alpha):
            cached=[]
            for i in range(3):
                cached.append(self.prob(a[folds!=i],a[folds==i],kind,cw,alpha))
            best=None
            for tau in TAUS:
                p=np.empty((len(a),4))
                for i,(raw,prior) in enumerate(cached):
                    p[folds==i]=adjust(raw,prior,tau)
                s=metric(self.y[a],p)
                self.screen.append(dict(scope="inner screening",fold=outer,model=kind,class_weight=cw,alpha=alpha,tau=tau,**s))
                rank=(s["macro_f1"],s["balanced_accuracy"],s["worst_recall"],-s["recall_gap"],s["accuracy"],-tau)
                if best is None or rank>best[0]: best=(rank,(cw,alpha,tau))
            return best
        choices=[sweep("log",cw,alpha) for cw in (False,True) for alpha in ALPHAS]
        _,(cw,alpha,_)=max(choices,key=lambda item:item[0])
        _,confirmed=sweep("fusion",cw,alpha)
        return choices,confirmed

    def outer(self,a,b,fold):
        choices,confirmed=self.tune(a,fold)
        predictions={}
        for _,(cw,alpha,tau) in choices:
            p,prior=self.prob(a,b,"log",cw,alpha)
            predictions[f"log-w{int(cw)}-a{alpha}"]=adjust(p,prior,tau)
        predictions[BASE]=np.mean([self.prob(a,b,k,True,0.)[0] for k in ("musical","fusion")],axis=0)
        cw,alpha,tau=confirmed
        p,prior=self.prob(a,b,"fusion",cw,alpha)
        predictions[CHALLENGER]=adjust(p,prior,tau)
        return predictions,confirmed


def continuous(y,p,w):
    result={}
    w=w/w.sum()
    for j,k in enumerate(("v","a")):
        u,v=y[:,j],p[:,j]
        err=u-v
        mu,mv=w@u,w@v
        varu,varv=w@((u-mu)**2),w@((v-mv)**2)
        cov=w@((u-mu)*(v-mv))
        mse=w@(err**2)
        for name,val in dict(mae=w@abs(err),rmse=np.sqrt(mse),r2=1-mse/varu if varu else np.nan,
                pearson=cov/np.sqrt(varu*varv) if varu*varv else np.nan,
                ccc=2*cov/(varu+varv+(mu-mv)**2) if varu+varv+(mu-mv)**2 else np.nan).items():
            result[k+"_"+name]=val
    return result


def report(df):
    records=[]
    for model,rows in df.groupby("model"):
        groups=[("pooled",rows),*[(f"fold-{i}",g) for i,g in rows.groupby("fold")],
                *[(f"boundary-{i}",g) for i,g in rows.groupby("boundary")],
                *[(f"source-{i}",g) for i,g in rows.groupby("source_subset")],
                *[(f"annotation-table-{i}",g) for i,g in rows.groupby("annotation_table")],
                *[(f"duration-{i}",g) for i,g in rows.groupby(np.where(rows.duration_s>46,"over46s","up_to46s"))]]
        for subset,g in groups:
            for unit in ("window","song"):
                w=np.ones(len(g)) if unit=="window" else 1/g.groupby("song").song.transform("size").to_numpy()
                cm=confusion_matrix(g.truth,g[list(LABELS)].to_numpy().argmax(1),labels=range(4),sample_weight=w)
                records.append(dict(scope="nested OOF",model=model,subset=subset,unit=unit,n=len(g),
                    confusion=json.dumps(cm.tolist()),**scores(cm),**continuous(g[["valence","arousal"]].to_numpy(),
                    g[["pred_v","pred_a"]].to_numpy(),w)))
    table=pd.DataFrame(records)
    folds=table[table.subset.str.startswith("fold-")].drop(columns="n")
    for stat in ("mean","std"):
        stats=folds.groupby(["model","unit"]).agg({k:stat for k in folds.select_dtypes("number")}).reset_index()
        table=pd.concat([table,stats.assign(subset="fold-"+stat,scope="nested OOF")],ignore_index=True)
    return table


def bootstrap(df):
    tables=[]
    for name in (BASE,CHALLENGER):
        rows=df[df.model==name]
        songs,idx=np.unique(rows.song,return_inverse=True)
        a=np.zeros((len(songs),4,4))
        np.add.at(a,(idx,rows.truth,rows[list(LABELS)].to_numpy().argmax(1)),1)
        tables.append(a)
    rng=np.random.default_rng(42)
    delta=[]
    for _ in range(2000):
        ix=rng.integers(len(songs),size=len(songs))
        delta.append(scores(tables[1][ix].sum(0))["macro_f1"]-scores(tables[0][ix].sum(0))["macro_f1"])
    return np.quantile(delta,[.025,.975]).tolist()


def development():
    f,_=partition_rows()
    raw=DEAM_FOLDS.read_bytes()
    leak=json.loads(FOLD_LEAKAGE.read_text())
    audit_data=json.loads(AUDIT.read_text())
    if (leak["fold_fingerprint"]!=digest(raw) or leak["possible_cross_partition_duplicate_songs"]
            or audit_data["invalid_mel_keys"] or audit_data["windows_past_end"] or
            any(d["mismatches"] for d in audit_data["alignment"].values())): raise ValueError("Audit/fold integrity failed")
    fold=pd.read_csv(DEAM_FOLDS,dtype={"song":str})
    meta=["feature","song","split"]
    if not f[meta].equals(fold[meta]): raise ValueError("Manifest changed; repeat audit")
    f=f.merge(fold,on=meta,validate="one_to_one")
    if not np.array_equal(f.fold,make_folds(f)): raise ValueError("Fold drift")
    x=read_features(f)
    code=b"".join(p.read_bytes() for p in [Path(__file__),Path(__file__).with_name("dataset.py")])
    versions="|".join(md.version(k) for k in ["numpy","pandas","scikit-learn","catboost","scipy"])
    fingerprint=digest(code+versions.encode()+raw+f[["valence","arousal"]].to_numpy().tobytes()+x.tobytes())
    return f,x,fingerprint


def verify_oof(df,f):
    expected=f.set_index("feature").fold.sort_index()
    for _,g in df.groupby("model"):
        if not g.set_index("feature").fold.sort_index().equals(expected):
            raise ValueError("OOF coverage or fold mismatch")
    p=df[list(LABELS)].to_numpy()
    if not np.isfinite(df[[*LABELS,"pred_v","pred_a"]]).all().all() or (p<0).any() or not np.allclose(p.sum(1),1):
        raise ValueError("Invalid OOF predictions")


def run():
    f,x,fp=development()
    study=Study(f,x,REPRODUCTION/"cache"/fp)
    ys=f[["valence","arousal"]].to_numpy()
    pieces=[]; configs=[]
    for i in range(5):
        a,b=np.where(f.fold!=i)[0],np.where(f.fold==i)[0]
        predictions,conf=study.outer(a,b,i)
        configs.append(conf)
        path=study.folder/f"reg-{i}.npy"
        if not path.exists():
            tmp=path.with_suffix(".tmp.npy")
            np.save(tmp,regressor(x.shape[1]).fit(x[a],ys[a]).predict(x[b]).clip(-1,1))
            tmp.replace(path)
        reg=np.load(path)
        for name,p in predictions.items():
            g=f.iloc[b].copy()
            g[list(LABELS)]=p
            g[["pred_v","pred_a"]]=reg
            pieces.append(g.assign(model=name,truth=study.y[b]))
    df=pd.concat(pieces,ignore_index=True)
    verify_oof(df,f)
    results=report(df)
    pooled=results.query("subset=='pooled' and unit=='window'").set_index("model")
    ci=bootstrap(df); base,new=pooled.loc[BASE],pooled.loc[CHALLENGER]
    accept=bool(ci[0]>0 and new.macro_f1>=base.macro_f1+.005 and new.balanced_accuracy>=base.balanced_accuracy and new.worst_recall>=base.worst_recall)
    final=study.tune(np.arange(len(f)),"development")[1] if accept else (True,0.,0.)
    REPRODUCTION.mkdir(parents=True,exist_ok=True)
    df.to_csv(REPRODUCTION/"audio_b0_oof_predictions.csv.gz",index=False)
    pd.concat([results,pd.DataFrame(study.screen)],ignore_index=True).to_csv(REPRODUCTION/"audio_b0_nested_cv_results.csv",index=False)
    save_json(REPRODUCTION/"audio_b0_selection.json",dict(fingerprint=fp,status="complete",selected=CHALLENGER if accept else BASE,
        final_weight_alpha_tau=final,outer_settings=configs,macro_f1_gain_interval=ci,threshold=.005))


def final():
    """One-time refit on all development windows and scoring of the historical test (already completed)."""
    folder=REFIT
    if (folder/"historical_results.json").is_file():
        raise SystemExit(f"The one-time DEAM historical test was completed; results are kept in {folder}")
    f,x,fp=development()
    selected=json.loads(SELECTION_FILE.read_text())
    if selected.get("status")!="complete" or selected["fingerprint"]!=fp: raise ValueError("No valid frozen selection")
    folder.mkdir(parents=True,exist_ok=True)
    cw,alpha,tau=selected["final_weight_alpha_tau"]
    y=f[["valence","arousal"]].to_numpy()
    kinds=["musical","fusion"] if selected["selected"]==BASE else ["fusion"]
    for k in kinds:
        m,prior=fit_clf(x[:,:309] if k=="musical" else x,quadrants(y),f.song,k,cw,alpha)
        joblib.dump(m,folder/(k+".joblib"))
    reg=regressor(x.shape[1]).fit(x,y)
    joblib.dump(reg,folder/"regression.joblib")
    save_json(folder/"bundle.json",dict(selection=selected,prior=prior.tolist(),classes=LABELS))
    test,_=partition_rows(test=True)
    tx=read_features(test,final=True)
    p=np.mean([adjust(probabilities(joblib.load(folder/(k+".joblib")),tx[:,:309] if k=="musical" else tx),prior,tau) for k in kinds],axis=0)
    target=test[["valence","arousal"]].to_numpy(); va=reg.predict(tx).clip(-1,1)
    test[list(LABELS)]=p; test[["pred_v","pred_a"]]=va
    test.to_csv(folder/"historical_predictions.csv",index=False)
    save_json(folder/"historical_results.json",dict(**metric(quadrants(target),p),**continuous(target,va,np.ones(len(tx)))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["audit","optimise","final"])
    with threadpool_limits(limits=4):
        {"audit":audit,"optimise":run,"final":final}[parser.parse_args().action]()
