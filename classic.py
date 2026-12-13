"""Fixed baselines, exact audit of the checkpoint and common-origin history experiment."""
import os
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
import numpy as np, pandas as pd, json,sys
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from data import get, LABELS, SPLITS, scores, savejson
from joblib import dump,load
LENGTHS=[25,50,100,200,400]

def features(x):
    # Match the original pandas column layout: reduce contiguous samples per axis.
    # Rounding of nearly constant channels can otherwise change tree split ties.
    x=np.ascontiguousarray(x.transpose(2,0,1)).transpose(1,2,0)
    return np.c_[x.mean(1),x.std(1)]

def build(x,kind):
    if kind=='RF':return features(x)
    if kind=='RF_recent':return np.c_[features(x),features(x[:,-25:])]
    return features(x[:,-int(kind):])

def rf(x,y,kind):
    return RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=5,max_features=3,
           class_weight='balanced_subsample',random_state=42,n_jobs=1).fit(build(x,kind),y)

def metapart(stage):
    if stage=='test':
        tr=pd.read_csv('results/development_windows.csv')
        te=pd.read_csv('results/test_windows.csv')
        return tr,te
    d=pd.read_csv('results/development_windows.csv')
    a,b=SPLITS[stage]
    return d[d.subject<=a].reset_index(drop=True),d[(d.subject>a)&(d.subject<=b)].reset_index(drop=True)

def same_endpoints(x,y,m):
    # Form consecutive, nonoverlapping 8 s blocks. No block crosses a participant or a gap.
    end=np.flatnonzero((m.window.values%4)==3)
    idx=end[:,None]+np.arange(-3,1)
    assert (m.subject.to_numpy()[idx]==m.subject.to_numpy()[end,None]).all()
    assert (m.segment.to_numpy()[idx]==m.segment.to_numpy()[end,None]).all()
    assert (m.end_row.values[end]-m.start_row.values[end-3]==399).all()
    return x[idx].reshape(-1,400,6), y[end],end

def fit_set(stage):
    if stage=='refit':
        assert Path('results/frozen.json').exists()
        x=np.load('cache/development.npy',mmap_mode='r')
        y=np.load('cache/development_ids.npz')['y']
        tr=pd.read_csv('results/development_windows.csv')
    else:
        x,y,_,_=get(stage);tr,_=metapart(stage)
    assert (tr.target==LABELS[y]).all()
    forest={kind:rf(x,y,kind) for kind in ['RF','RF_recent']}
    forest['Majority']=int(np.bincount(y).argmax())
    if stage in ['validation','refit']:
        x8,y8,end=same_endpoints(x,y,tr)
        for n in LENGTHS:forest[n]=rf(x8,y8,n)
        savejson('logs/'+stage+'_history.json',{'n_train':len(end),'targets':np.bincount(y8,minlength=7).tolist()})
    if stage=='refit':dump(forest,'cache/forests.joblib',compress=2)
    else:predict_set(stage,forest)

def predict_set(stage,forest):
    _,_,x,y=get(stage)
    tr,m=metapart(stage)
    assert np.array_equal(m.target.to_numpy(),LABELS[y])
    p=m[['subject','end_row','target']].copy()
    p['Majority']=LABELS[forest['Majority']]
    for kind in ['RF','RF_recent']:p[kind]=LABELS[forest[kind].predict(build(x,kind))]
    if stage=='validation':
        chk=pd.read_csv('checkpoint/results/predictions.csv')
        assert np.array_equal(p[['subject','target','Majority','RF']].values,chk[['subject','target','Majority','Forest']].values)
    p.to_csv('results/'+stage+'_classic.csv',index=False)
    if stage in ['test','validation']:
        x8,y8,idx=same_endpoints(x,y,m)
        h=m.loc[idx,['subject','segment','end_row','end_time','target']].copy()
        for n in LENGTHS:
            h[f'samples_{n}']=LABELS[forest[n].predict(build(x8,n))]
        h.to_csv('results/'+stage+'_history_predictions.csv',index=False)
    print('Classical predictions:',stage,len(p),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='development':
        for stage in ['forward1','forward2','validation']:fit_set(stage)
    elif sys.argv[1]=='refit':fit_set('refit')
    else:raise ValueError('development or refit')
