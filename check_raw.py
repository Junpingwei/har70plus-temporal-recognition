"""Reconcile derived metadata to original annotations, without fitting or predicting."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from data import sha, ARCHIVE_SHA, LABELS

def audit(archive,development):
    assert sha(archive)==ARCHIVE_SHA
    result=Path("results")
    groups=["development"]
    if not development:
        assert (result/"test_receipt.json").is_file()
        groups+=["test"]
    meta=pd.concat([pd.read_csv(result/(part+"_windows.csv")) for part in groups],ignore_index=True)
    totals=pd.concat([pd.read_csv(result/(part+"_audit.csv")) for part in groups]).set_index("subject")
    report=[]
    with zipfile.ZipFile(archive) as f:
        for person,obs in meta.groupby("subject"):
            with f.open("har70plus/%d.csv"%person) as stream:
                original=pd.read_csv(stream,usecols=["timestamp","label"])
            tm=pd.to_datetime(original.timestamp,format="mixed")
            labels=original.label.to_numpy()
            assert np.isin(labels,LABELS).all() and (tm.diff().iloc[1:]>pd.Timedelta(0)).all()
            seg=(tm.diff()>pd.Timedelta(milliseconds=40)).cumsum()
            starts=seg.groupby(seg).cumcount().to_numpy()
            last=np.flatnonzero(starts%100==99)
            np.testing.assert_array_equal(last,obs.end_row)
            np.testing.assert_array_equal(last-99,obs.start_row)
            np.testing.assert_array_equal(seg.iloc[last],obs.segment)
            np.testing.assert_array_equal(starts[last]//100,obs.window)
            np.testing.assert_array_equal(labels[last],obs.target)
            np.testing.assert_array_equal(tm.iloc[last],pd.to_datetime(obs.end_time,format="mixed"))
            np.testing.assert_array_equal(tm.iloc[last-99],pd.to_datetime(obs.start_time,format="mixed"))
            switched=original.label.ne(original.label.shift()) & seg.eq(seg.shift())
            changes=pd.Series(np.arange(len(labels))).where(switched).groupby(seg).ffill().fillna(-1).astype(int)
            onset=changes.iloc[last].to_numpy()
            np.testing.assert_array_equal(onset,obs.onset_row)
            elapsed=(tm.iloc[last].to_numpy()-tm.iloc[np.maximum(onset,0)].to_numpy())/np.timedelta64(1,"ms")
            elapsed[onset<0]=np.nan
            np.testing.assert_allclose(elapsed,obs.ms_since_switch,equal_nan=True)
            by_window=switched.rolling(99).sum().iloc[last].to_numpy()
            np.testing.assert_array_equal(by_window,obs.n_changes)
            np.testing.assert_array_equal(by_window>0,obs.mixed)
            purity=[np.mean(labels[k-99:k+1]==labels[k]) for k in last]
            np.testing.assert_allclose(purity,obs.purity)
            diff=np.where(starts[last]==99,-1,(labels[last]!=np.roll(labels[last],1)).astype(int))
            np.testing.assert_array_equal(diff,obs.endpoint_change)
            row=totals.loc[person]
            assert row["rows"]==len(tm) and row.gaps==seg.max() and row.tail_rows==len(tm)-len(last)*100
            report.append(dict(subject=int(person),rows=len(labels),checked_endpoints=len(last),
                       mixed=int((by_window>0).sum()),switch_age_known=int((onset>=0).sum())))
    print("Verified all endpoint labels, times, segment boundaries and transition annotations:",len(meta))
    if not development:
        (result/"raw_verification.json").write_text(json.dumps(dict(status="PASS",sha256=ARCHIVE_SHA,
             windows=len(meta),participants=report),indent=2)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--development",action="store_true")
    args=ap.parse_args()
    audit(args.archive,args.development)
