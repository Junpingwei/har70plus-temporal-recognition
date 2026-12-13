"""Cross-check omission sensitivity, within-person contrasts and transition analyses."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from data import LABELS, SEEDS
from analyze import METHODS, DEEP

def f7(y,p):
    return f1_score(y,p,labels=LABELS,average="macro",zero_division=0)

def validate():
    root=Path("results")
    means=pd.read_csv(root/"mean_scores.csv").query("input=='original' and who=='pooled'")
    means=means.set_index(["stage","method","group"])
    paired=pd.read_csv(root/"paired_by_run.csv").set_index(["stage","method","seed","who"])
    sustained=pd.read_csv(root/"sustained_by_run.csv").set_index(["stage","method","seed","who"])
    classes=pd.read_csv(root/"per_class_by_run.csv").query("who=='pooled' and group=='all'")
    classes=classes.set_index(["stage","method","seed","code"])
    count=bouts_checked=0
    for stage in ["validation","test"]:
        predictions=pd.read_csv(root/(stage+"_predictions.csv"))
        windows=pd.read_csv(root/("test_windows.csv" if stage=="test" else "development_windows.csv"))
        windows=windows[windows.subject.isin(predictions.subject)].reset_index(drop=True)
        labels=windows.target.to_numpy()
        participants=windows.subject.to_numpy()
        persons=np.unique(participants)
        assert len(persons)==3
        groups={"pooled":np.ones(len(labels),dtype=bool)}
        for who in persons:
            groups[str(who)]=participants==who
            groups[f"omit_{who}"]=participants!=who
        interval_breaks=[0,500,1000,2000,4000,8000,np.inf]
        bins=pd.cut(windows.ms_since_switch,interval_breaks,right=False,labels=False)
        age_tags=["after_0-0.5","after_0.5-1","after_1-2","after_2-4","after_4-8","after_8+"]
        strata={tag:(bins==i).to_numpy() for i,tag in enumerate(age_tags)}
        strata["left_censored"]=bins.isna().to_numpy()
        assert sum(v.sum() for v in strata.values())==len(labels)
        for j,tag in enumerate(["first","repeat","changed"]):
            strata[tag]=windows.endpoint_change.to_numpy()==j-1
        # Locate every observed transition with at least three decisions using offsets.
        on=windows.onset_row.to_numpy()
        boundary=np.r_[True,(on[1:]!=on[:-1])|(participants[1:]!=participants[:-1])]
        ix=np.flatnonzero((on[:-2]>=0)&boundary[:-2]&~boundary[1:-1]&~boundary[2:])
        assert len(ix)>0
        bouts_checked+=len(ix)
        for method in METHODS:
            all_errors=[]
            for seed in SEEDS if method in DEEP else [0 if method=="Majority" else 42]:
                key=f"{method}_{seed}" if method in DEEP else method
                yhat=predictions[key].to_numpy()
                ok=yhat==labels
                all_errors.append(~ok)
                if method in DEEP+["RF_recent"]:
                    for who,mask in groups.items():
                        diff=f7(labels[mask],yhat[mask])-f7(labels[mask],predictions.RF.to_numpy()[mask])
                        row=paired.loc[(stage,method,seed,who)]
                        assert row.n==mask.sum() and np.isclose(row.delta_fixed7,diff,atol=1e-9)
                        count+=1
                for code in LABELS:
                    c=classes.loc[(stage,method,seed,code)]
                    assert (c.support,c.tp,c.fp)==((labels==code).sum(),((yhat==code)&ok).sum(),((yhat==code)&~ok).sum())
                r=sustained.loc[(stage,method,seed,"pooled")]
                assert r.bouts==len(ix)
                hits=np.column_stack([ok[ix+i] for i in range(3)])
                np.testing.assert_allclose(hits.mean(0),r[["first","second","third"]].to_numpy(float))
                assert np.isclose(r.ever_by_third,hits.any(1).mean())
            for tag,mask in strata.items():
                r=means.loc[(stage,method,tag)]
                assert r.n==mask.sum()
                if mask.any():
                    assert np.isclose(r.error,np.asarray(all_errors)[:,mask].mean())
    print("Checked",count,"paired contrasts and",bouts_checked,"observed sustained bouts. Class and time-bin counts agree.")

if __name__=="__main__":
    validate()
