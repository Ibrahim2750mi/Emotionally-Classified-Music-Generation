import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from src.audio import classifier_selection as v
from src.audio import dataset as d


def sample():
    rng=np.random.default_rng(32)
    groups=np.repeat(np.arange(40),3)
    y=rng.uniform(-1,1,(len(groups),2))
    frame=pd.DataFrame(dict(song=groups.astype(str),group=groups//2,valence=y[:,0],arousal=y[:,1],
                            feature=[str(i) for i in range(len(y))]))
    return frame,rng.normal(size=(len(frame),6))


def test_group_coverage_and_reuse():
    f,_=sample()
    a=d.make_folds(f)
    np.testing.assert_array_equal(a,d.make_folds(f))
    assert set(a)==set(range(5))
    assert f.assign(fold=a).groupby("group").fold.nunique().max()==1
    assert f.assign(fold=a).groupby("song").fold.nunique().max()==1


def test_alignment_and_finite():
    z=dict(keys=["b","a"],music=np.array([[2.],[1.]]))
    assert d.aligned(z,["a","b"],"music",1).ravel().tolist()==[1,2]
    for keys in (["a","a"],["a","c"]):
        with pytest.raises(ValueError): d.aligned(z,keys,"music",1)
    z["music"][0]=np.nan
    with pytest.raises(ValueError): d.aligned(z,["a","b"],"music",1)


def test_no_test_payload(tmp_path):
    path=tmp_path/"deam.csv"
    path.write_text("song,source,feature,start_ms,valence,arousal,split\n1,x,k,0,0.3,0.4,train\n2,unparseable,test\n")
    f,ids=d.partition_rows(path=path)
    assert f.song.tolist()==["1"] and ids["2"]=="test"
    with pytest.raises(ValueError,match="barred"): d.read_features(pd.DataFrame({"split":["test"]}))


def test_train_only_and_adjustment():
    f,x=sample()
    y=d.quadrants(f[["valence","arousal"]].to_numpy())
    model,pri=v.fit_clf(x[:80],y[:80],f.song[:80],"log",True,.5)
    np.testing.assert_allclose(model.steps[0][1].mean_,x[:80].mean(0))
    np.testing.assert_allclose(pri,np.bincount(y[:80])/80)
    p=v.probabilities(model,x[80:]+100)
    assert p.shape==(40,4) and np.isfinite(p).all()
    p=np.array([[.2,.3,.1,.4]])
    np.testing.assert_allclose(v.adjust(p,pri,0),p)
    corrected=p/pri
    np.testing.assert_allclose(v.adjust(p,pri,1),corrected/corrected.sum())
    w,_=v.weights(y[:80],f.song[:80],True,1.)
    assert w.mean()==pytest.approx(1)


def test_prediction_class_order():
    class Fake:
        classes_=np.array([2,0,3,1])
        def predict_proba(self,x): return np.array([[.1,.2,.3,.4]])
    np.testing.assert_allclose(v.probabilities(Fake(),[0]),[[.2,.4,.1,.3]])


def test_oof_integrity():
    f,_=sample()
    f["fold"]=d.make_folds(f)
    g=f.assign(model="demo",pred_v=0.,pred_a=0.)
    for label in v.LABELS: g[label]=.25
    v.verify_oof(g,f)
    with pytest.raises(ValueError,match="coverage"): v.verify_oof(g.iloc[1:],f)
    g.loc[0,"pred_v"]=np.inf
    with pytest.raises(ValueError,match="Invalid"): v.verify_oof(g,f)


def test_metric_breakdowns():
    f,_=sample()
    f["fold"]=d.make_folds(f)
    f=f.assign(model=v.BASE,pred_v=f.valence,pred_a=f.arousal,source_subset="unknown",
               annotation_table="fixture",boundary=f.valence.abs()<.05,duration_s=45.)
    f["truth"]=d.quadrants(f[["valence","arousal"]].to_numpy())
    f[v.LABELS]=np.eye(4)[f.truth]
    t=v.report(f)
    assert set(t.unit)=={"window","song"}
    assert {"fold-mean","fold-std","pooled","source-unknown"}<=set(t.subset)
    assert (t.loc[t.subset=="pooled","macro_f1"]==1).all()


def test_synthetic_outer_and_regression(tmp_path,monkeypatch):
    f,x=sample()
    original=v.estimator
    def small(kind):
        model=original(kind)
        if kind!="log": model.set_params(iterations=2,depth=2)
        return model
    monkeypatch.setattr(v,"estimator",small)
    folds=d.make_folds(f)
    a,b=np.where(folds!=0)[0],np.where(folds==0)[0]
    study=v.Study(f,x,tmp_path)
    pred,choice=study.outer(a,b,0)
    assert len(pred)==8 and choice[2] in v.TAUS
    for p in pred.values():
        assert len(p)==len(b) and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1),1)
    target=f[["valence","arousal"]].to_numpy()
    reg=v.regressor(x.shape[1]).set_params(nystroem__n_components=8).fit(x[a],target[a])
    assert np.isfinite(reg.predict(x[b])).all()
    s=v.metric(study.y[b],pred[v.BASE])
    assert s["macro_f1"]==pytest.approx(f1_score(study.y[b],pred[v.BASE].argmax(1),average="macro",labels=range(4),zero_division=0))
    paths={p:p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    pred2,_=study.outer(a,b,0)
    np.testing.assert_equal(pred2[v.CHALLENGER],pred[v.CHALLENGER])
    assert paths=={p:p.stat().st_mtime_ns for p in tmp_path.iterdir()}
