"""Additional development-only Topic 23 comparison. Reuse the exact RF endpoints."""
import os
for v in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd,zipfile,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from data import AXES,LABELS,ARCHIVE_SHA,sha,scores,SEEDS,savejson

def windows(frame):
    t=frame.timestamp.to_numpy('datetime64[ns]')
    gaps=np.r_[0,np.flatnonzero(np.diff(t)>np.timedelta64(40,'ms'))+1,len(frame)]
    ix=np.concatenate([a+np.arange((b-a)//100)*100 for a,b in zip(gaps,gaps[1:])])
    return (frame[AXES].to_numpy()[ix[:,None]+np.arange(100)],
            np.searchsorted(LABELS,frame.label.to_numpy()[ix+99]),t[ix+99])

def build(archive):
    assert sha(archive)==ARCHIVE_SHA
    base=[];early={};future={}
    rf=pd.read_csv('checkpoint/results/transfer/predictions.csv')
    with zipfile.ZipFile(archive) as f:
        for i in range(501,513):
            with f.open(f'har70plus/{i}.csv') as fp:df=pd.read_csv(fp,parse_dates=['timestamp'])
            if i<=506:
                base.append(windows(df))
                continue
            cut=df.timestamp.iloc[0]+pd.Timedelta(minutes=10)
            early[i]=tuple(u[:200] for u in windows(df[df.timestamp<cut]))
            if i>=510:
                future[i]=windows(df[df.timestamp>=cut+pd.Timedelta(seconds=2)])
                m=rf[rf.id==i]
                assert np.array_equal(m.target,LABELS[future[i][1]])
                assert np.array_equal(pd.to_datetime(m.end,format='mixed').to_numpy('datetime64[ns]'),future[i][2])
    common=tuple(np.concatenate(l) for l in zip(*base))
    for k,block in early.items():
        assert len(block[0])==200 and len(common[0])==7084
        assert max(block[2])<min(future[max(k,510)][2])
    return common,early,future

def cnn():
    return nn.Sequential(nn.Conv1d(6,16,7,stride=2,padding=3),nn.GELU(),
             nn.Conv1d(16,32,5,stride=2,padding=2),nn.GELU(),
             nn.Conv1d(32,32,3,stride=2,padding=1),nn.GELU(),
             nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.1),nn.Linear(32,7))

def fit_one(job):
    donor,seed=job
    outfile=Path(f'cache/cnn_{donor}_{seed}.csv')
    x0=np.concatenate([core[0],pre[donor][0]])
    y=torch.tensor(np.concatenate([core[1],pre[donor][1]]),dtype=torch.long)
    weights=torch.tensor(np.bincount(y.numpy(),minlength=7)**(-.5),dtype=torch.float32)
    weights/=weights.mean()
    pieces=[]
    for normalized in [False,True]:
        mu,sd=(x0.mean((0,1)),x0.std((0,1))) if normalized else (0.,1.)
        def format_x(x):
            return torch.tensor((x-mu)/sd,dtype=torch.float32).transpose(1,2).contiguous()
        x=format_x(x0)
        torch.manual_seed(seed);model=cnn()
        g=torch.Generator().manual_seed(seed+1000)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        for ep in range(10):
            for ix in torch.randperm(len(x),generator=g).split(128):
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(x[ix]),y[ix],weight=weights)
                loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            for person in (list(post) if donor<510 else [donor]):
                test=post[person]
                pred=model(format_x(test[0])).argmax(1).numpy()
                pieces.append(pd.DataFrame(dict(subject=person,added=donor,seed=seed,normalized=int(normalized),
                      end_time=test[2],target=LABELS[test[1]],predicted=LABELS[pred])))
    pd.concat(pieces,ignore_index=True).to_csv(outfile,index=False)
    print('finished',donor,seed,flush=True)

def reduce_results(jobs):
    p=pd.concat([pd.read_csv(f'cache/cnn_{a}_{b}.csv') for a,b in jobs],ignore_index=True)
    p.to_csv('results/cnn_transfer_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rows=[]
    for (subject,seed,norm,added),d in p.groupby(['subject','seed','normalized','added']):
        assert added==subject or added in [507,508,509]
        s=scores(np.searchsorted(LABELS,d.target),np.searchsorted(LABELS,d.predicted))
        rows.append(dict(subject=subject,seed=seed,normalized=norm,added=added,**s))
    full=pd.DataFrame(rows)
    full.to_csv('results/cnn_transfer_donor.csv',index=False)
    contrasts=[]
    for (id,seed,norm),d in full.groupby(['subject','seed','normalized']):
        own=d[d.added==id].iloc[0]
        other=d[d.added!=id]
        assert len(d)==4 and d.n.nunique()==1
        row=dict(subject=id,seed=seed,normalized=norm,n=int(own.n))
        for metric in ['accuracy','fixed7','present']:
            row[metric+'_own']=own[metric]
            row[metric+'_other']=other[metric].mean()
            row[metric+'_gain']=own[metric]-other[metric].mean()
        contrasts.append(row)
    tab=pd.DataFrame(contrasts)
    tab.to_csv('results/cnn_transfer_paired.csv',index=False)
    ans=tab.drop(columns=['subject','seed','n']).groupby('normalized').mean()
    ans.to_csv('results/cnn_transfer_mean.csv')
    print(ans.to_string())
if __name__=='__main__':
    import multiprocessing as mp
    torch.set_num_threads(1)
    core,pre,post=build(sys.argv[1])
    jobs=[(donor,seed) for seed in SEEDS for donor in range(507,513)]
    if sys.platform.startswith('linux') and int(sys.argv[2])>1:
        with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:pool.map(fit_one,jobs,chunksize=1)
    else:
        for job in jobs:fit_one(job)
    reduce_results(jobs)
