"""Topic 23. An exploratory matched-size comparison strictly inside IDs 501–512."""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--archive', type=Path, default=Path('data/har70.zip'))
parser.add_argument('--out', type=Path, default=Path('results'))
args = parser.parse_args()
out = args.out / 'transfer'
out.mkdir(parents=True,exist_ok=True)
base_ids = list(range(501,507))
donors = [507,508,509]
people = [510,511,512]
codes = [1,3,4,5,6,7,8]
channels = ['back_x','back_y','back_z','thigh_x','thigh_y','thigh_z']
cols = [word+'_'+axis for word in ['mean','sd'] for axis in channels]
def windows(sid,df):
    # Cut raw blocks first. Restart the stride at each new block or discontinuity.
    dates = df.timestamp.to_numpy('datetime64[ns]')
    edge = np.r_[0,np.flatnonzero(np.diff(dates)>np.timedelta64(40,'ms'))+1,len(df)]
    X = df[channels].to_numpy()
    segments = []
    for lo,hi in zip(edge[:-1],edge[1:]):
        n = (hi-lo)//100
        if not n:
            continue
        a = lo+100*np.arange(n)
        b = a+99
        x = X[lo:lo+n*100].reshape(n,100,6)
        block = pd.DataFrame(np.c_[x.mean(axis=1),x.std(axis=1)],columns=cols)
        block['id']=sid
        block['start']=dates[a]
        block['end']=dates[b]
        block['target']=df.label.to_numpy()[b]
        block['mixed']=(df.label.to_numpy()[lo:lo+n*100].reshape(n,100)!=block.target.to_numpy()[:,None]).any(1)
        segments.append(block)
    return pd.concat(segments,ignore_index=True)

def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.10g',na_rep='NA')
core, early, later, audit = [],{},{},[]
with zipfile.ZipFile(args.archive) as z:
    for sid in base_ids+donors+people:
        with z.open(f'har70plus/{sid}.csv') as f:
            df = pd.read_csv(f,parse_dates=['timestamp'])
        assert (df.timestamp.diff().iloc[1:]>pd.Timedelta(0)).all()
        assert np.isfinite(df[channels]).all().all() and df.label.isin(codes).all()
        if sid in base_ids:
            core.append(windows(sid,df))
            continue
        split = df.timestamp.iloc[0]+pd.Timedelta(minutes=10)
        early[sid]=windows(sid,df[df.timestamp<split])
        if sid in people:
            later[sid]=windows(sid,df[df.timestamp>=split+pd.Timedelta(seconds=2)])
            assert later[sid].start.min()-early[sid].end.max()>=pd.Timedelta(seconds=2)
        audit.append([sid,split,len(early[sid]),len(later[sid]) if sid in people else 0])
core=pd.concat(core,ignore_index=True)
k=min([200]+[len(q) for q in early.values()])
for sid in early:
    early[sid]=early[sid].iloc[:k].copy()
assert k>0
print('Shared windows:',len(core),'Matched supplement:',k)
m=pd.DataFrame(audit,columns=['person','ten_minute_cut','early_windows_available','evaluation_windows'])
m['early_windows_used']=k
m['common_pool_windows']=len(core)
m['last_added_time']=[early[i].end.max() for i in m.person]
m['first_scored_start']=[later[i].start.min() if i in people else pd.NaT for i in m.person]
m['last_scored_end']=[later[i].end.max() if i in people else pd.NaT for i in m.person]
save(m,'blocks')
composition=[]
for group,data in [('core',core),*[(str(i)+'_early',e) for i,e in early.items()],*[(str(i)+'_late',e) for i,e in later.items()]]:
    composition.append([group,*[int((data.target==j).sum()) for j in codes]])
save(pd.DataFrame(composition,columns=['block']+[str(c) for c in codes]),'supports')
# Pre-compute each training arm once. A control arm is reused across all 3 targets.
models={}
for sid,block in early.items():
    train = pd.concat([core,block],ignore_index=True)
    assert len(train)==len(core)+k and set(train.id)==set(base_ids+[sid])
    rf=RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=5,
                              class_weight='balanced_subsample',random_state=42,n_jobs=1)
    models[sid]=rf.fit(train[cols],train.target)
rows, preds = [], []
for person,test in later.items():
    obs=test[['id','start','end','target','mixed']].copy()
    for sid in donors+[person]:
        assert core.end.max()<test.start.min() and early[sid].end.max()<test.start.min()
        guess=models[sid].predict(test[cols])
        obs['pred_'+str(sid)]=guess
        y=test.target.to_numpy()
        f1=lambda labs:f1_score(y,guess,average='macro',labels=labs,zero_division=0)
        rows.append([person,'own' if sid==person else 'other',sid,len(y),int((y==guess).sum()),
                     (y==guess).mean(),f1(np.unique(y)),f1(codes)])
    obs.rename(columns={'pred_'+str(person):'pred_own'},inplace=True)
    preds.append(obs)
pred=pd.concat(preds,ignore_index=True)
assert not pred.duplicated(['id','end']).any()
save(pred,'predictions')
s=pd.DataFrame(rows,columns=['person','arm','added_subject','n','correct','accuracy','present','fixed7'])
save(s,'scores_by_donor')
paired=s.groupby(['person','arm'])[['accuracy','present','fixed7']].mean().unstack()
r=pd.DataFrame({'n':s.groupby('person').n.first()})
for metric in ['accuracy','present','fixed7']:
    a=paired[metric]
    r[metric+'_other']=a.other
    r[metric+'_own']=a.own
    r[metric+'_gain']=a.own-a.other
r=r.reset_index()
save(r,'paired')
save(r.drop(columns=['n','person']).mean().to_frame().T,'person_mean')
print(s.round(5).to_string(index=False))
print(r.round(6).to_string(index=False))
print('Means (equal weight per target):', r.drop(columns=['n','person']).mean().to_dict())
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(9.6,3.5),sharey=True)
for ax,metric,mult,title in zip(axs,['accuracy','fixed7'],[100,1],['Accuracy change (percentage points)','Fixed-seven macro-F1 change']):
    xx=[]
    for j,person in enumerate(people):
        ss=s[s.person==person]
        diff=(ss[ss.arm=='own'][metric].iloc[0]-ss[ss.arm=='other'][metric].to_numpy())*mult
        xx.extend(diff)
        ax.plot([min(diff),max(diff)],[j,j],c='#99b0bc',lw=2,zorder=1)
        ax.scatter(diff,j+np.array([-.09,0,.09]),s=19,c='#8a9fae',zorder=2)
        ax.scatter(diff.mean(),j,s=68,marker='D',color='#00716c',edgecolor='white',zorder=4)
    av=r[metric+'_gain'].mean()*mult
    ax.scatter(av,3,s=70,marker='D',color='#c4552c',zorder=4)
    ax.set_yticks(range(4),['510','511','512','Mean'])
    ax.set_ylim(3.6,-.6)
    ax.axvline(0,linestyle='--',color='#576778',linewidth=1)
    ax.axhline(2.54,color='#cadae1',linewidth=.8)
    span=max(max(xx),0)-min(min(xx),0)
    ax.set_xlim(min(min(xx),0)-.11*span,max(max(xx),0)+.13*span)
    ax.set_title(title,fontsize=11,loc='left',fontweight='bold')
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0)
fig.text(.01,.036,'Own early windows minus other-person windows. Dots show donor comparisons. Diamonds show means.',fontsize=10,color='#314c5d')
fig.tight_layout(rect=(0,.08,1,1))
for ext in ['png','pdf']:
    fig.savefig(out/('paired.'+ext),dpi=200,bbox_inches='tight')
plt.close(fig)
