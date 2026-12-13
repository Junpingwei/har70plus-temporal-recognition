"""Recompute development scores directly from confusion counts, without sklearn."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=Path('results'))
p.add_argument('--archive',type=Path,default=None,help='Accepted for compatibility with run.py, never read here')
src=p.parse_args().out/'transfer'
d=pd.read_csv(src/'predictions.csv')
a=pd.read_csv(src/'blocks.csv')
q=pd.read_csv(src/'scores_by_donor.csv')
s=pd.read_csv(src/'paired.csv').set_index('person')
assert set(d.id)=={510,511,512} and len(d)==2792
assert not d.duplicated(['id','end']).any() and (a.early_windows_used==200).all()
assert (a.common_pool_windows==7084).all() and len(q)==12
times=a.set_index('person')
for who,b in d.groupby('id'):
    y=b.target.to_numpy()
    t=pd.to_datetime(b.start,format='mixed').min()
    assert t>=pd.Timestamp(times.loc[who,'ten_minute_cut'])+pd.Timedelta(seconds=2)
    values=[]
    for source in [507,508,509,who]:
        assert pd.Timestamp(times.loc[source,'last_added_time'])<t
        pred=b['pred_own' if source==who else 'pred_'+str(source)].to_numpy()
        f=[]
        for k in [1,3,4,5,6,7,8]:
            if (y==k).any():
                f.append(2*((y==k)&(pred==k)).sum()/((y==k).sum()+(pred==k).sum()))
        v=np.array([(y==pred).mean(),np.mean(f),sum(f)/7])
        values.append(v)
        row=q[(q.person==who)&(q.added_subject==source)].iloc[0]
        assert row.n==len(b) and int(row.correct)==int((y==pred).sum())
        np.testing.assert_allclose(v,row[['accuracy','present','fixed7']].to_numpy(float),atol=1e-9)
    gain=values[3]-np.mean(values[:3],axis=0)
    np.testing.assert_allclose(gain,s.loc[who,['accuracy_gain','present_gain','fixed7_gain']],atol=1e-9)
np.testing.assert_allclose(s.drop(columns='n').mean(),pd.read_csv(src/'person_mean.csv').iloc[0],atol=1e-9)
print('All person and donor comparisons agree with independent count-based scores.')
