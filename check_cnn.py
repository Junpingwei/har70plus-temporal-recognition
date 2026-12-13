"""Independent endpoint and score checks for the supplementary CNN experiment."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from data import LABELS, SEEDS

def main():
    base=Path("results")
    rf=pd.read_csv("checkpoint/results/transfer/predictions.csv")
    cnn=pd.read_csv(base/"cnn_transfer_predictions.csv.gz")
    donor=pd.read_csv(base/"cnn_transfer_donor.csv").set_index(["subject","seed","normalized","added"])
    paired=pd.read_csv(base/"cnn_transfer_paired.csv").set_index(["subject","seed","normalized"])
    summary=pd.read_csv(base/"cnn_transfer_mean.csv").set_index("normalized")
    assert len(cnn)==len(rf)*4*len(SEEDS)*2 and len(rf)==2792
    assert len(donor)==72 and len(paired)==18
    assert cnn.predicted.isin(LABELS).all()
    for (person,seed,norm),g in cnn.groupby(["subject","seed","normalized"]):
        t=rf.loc[rf.id==person]
        assert seed in SEEDS and norm in [0,1] and set(g.added)=={507,508,509,person}
        trial=[]
        for who in [507,508,509,person]:
            p=g.loc[g.added==who]
            np.testing.assert_array_equal(t.target,p.target)
            np.testing.assert_array_equal(pd.to_datetime(t.end,format="mixed"),pd.to_datetime(p.end_time,format="mixed"))
            obs=p.target.to_numpy()
            pred=p.predicted.to_numpy()
            row=donor.loc[(person,seed,norm,who)]
            vals=[accuracy_score(obs,pred), f1_score(obs,pred,labels=LABELS,average="macro",zero_division=0),
                  f1_score(obs,pred,labels=np.unique(obs),average="macro",zero_division=0)]
            assert len(t)==row["n"]
            np.testing.assert_allclose(vals,row[["accuracy","fixed7","present"]])
            trial.append(vals)
        s=paired.loc[(person,seed,norm)]
        for name,vals in [("own",trial[-1]),("other",np.mean(trial[:3],axis=0)),("gain",trial[-1]-np.mean(trial[:3],axis=0))]:
            np.testing.assert_allclose(vals,s[[k+"_"+name for k in ("accuracy","fixed7","present")]],atol=1e-9)
    np.testing.assert_allclose(paired.drop(columns="n").groupby(level="normalized").mean(),summary,atol=1e-9)
    print("All 72 CNN evaluations match the RF endpoints and independently recomputed scores.")

if __name__=="__main__":
    main()
