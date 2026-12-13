"""Gap-aware HAR70+ endpoint data. Only the final stage opens 516–518."""
from pathlib import Path
import numpy as np, pandas as pd, zipfile, hashlib, json, argparse
from urllib.request import urlretrieve

ARCHIVE_SHA='5db89b85c1a4f494f51fcc6661eb2ad41dd7efbc4799c776e794c56fb439e5c3'
NAMES=['Walk','Shuffle','Upstairs','Downstairs','Stand','Sit','Lie']
LABELS=np.array([1,3,4,5,6,7,8])
AXES=['back_x','back_y','back_z','thigh_x','thigh_y','thigh_z']
SPLITS={'forward1':(506,509),'forward2':(509,512),'validation':(512,515),'test':(515,518)}
SEEDS=[17,42,73]
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def savejson(f,ob):Path(f).write_text(json.dumps(ob,indent=2,sort_keys=True)+'\n')
def records(path,sid):
    frame=pd.read_csv(path)
    t=pd.to_datetime(frame.timestamp).to_numpy('datetime64[ns]')
    x=frame[AXES].to_numpy(dtype='float64')
    y=frame.label.to_numpy()
    assert not frame.isna().any().any() and np.isfinite(x).all() and np.isin(y,LABELS).all()
    dt=np.diff(t)
    assert (dt>np.timedelta64(0,'ns')).all() and not frame.duplicated().any()
    edges=np.r_[0,np.flatnonzero(dt>np.timedelta64(40,'ms'))+1,len(x)]
    chunks=[]; ds=[]
    for seg,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        n=(b-a)//100
        if not n:continue
        left=a+np.arange(n)*100; right=left+99
        xw=x[a:a+n*100].reshape(n,100,6)
        yw=y[a:a+n*100].reshape(n,100)
        sw=np.diff(yw,axis=1)!=0; mixed=sw.any(1)
        onset=np.where(mixed,99-sw[:,::-1].argmax(1),0)
        elapsed=(t[right]-t[left+onset])/np.timedelta64(1,'ms')
        # Count only transitions whose start is observed within this uninterrupted segment.
        starts=right.copy()
        changes=np.flatnonzero(y[a+1:b]!=y[a:b-1])+a+1
        idx=np.searchsorted(changes,right,side='right')-1
        has=idx>=0
        starts[has]=changes[idx[has]]
        age=(t[right]-t[starts])/np.timedelta64(1,'ms')
        d=pd.DataFrame(dict(subject=sid,segment=seg,window=np.arange(n),start_row=left,end_row=right,
             start_time=t[left],end_time=t[right],target=yw[:,-1],mixed=mixed.astype(int),
             n_changes=sw.sum(1),purity=(yw==yw[:,[-1]]).mean(1),
             ms_since_switch=np.where(has,age,np.nan),onset_row=np.where(has,starts,-1),
             previous_label=np.where(has,y[starts-1],-1),
             endpoint_change=np.r_[-1,(np.diff(yw[:,-1])!=0).astype(int)]))
        assert np.allclose(age[mixed],elapsed[mixed])
        ds.append(d);chunks.append(xw)
    m=pd.concat(ds,ignore_index=True)
    audit={'subject':sid,'rows':len(frame),'gaps':len(edges)-2,'tail_rows':len(frame)-100*len(m),'windows':len(m),
           'mixed_windows':int(m.mixed.sum()),'first':str(t[0]),'last':str(t[-1]),'median_ms':np.median(dt/np.timedelta64(1,'ms')),
           'missing':int(frame.isna().sum().sum()),'duplicate_times':int((dt==np.timedelta64(0,'ns')).sum())}
    return np.concatenate(chunks),m,audit

def prepare(archive,part):
    if part=='test':
        assert Path('results/frozen.json').exists(), 'Freeze the development settings first'
    if not Path(archive).exists():
        Path(archive).parent.mkdir(parents=True,exist_ok=True)
        urlretrieve('https://archive.ics.uci.edu/static/public/780/har70.zip',archive)
    assert sha(archive)==ARCHIVE_SHA, 'UCI archive differs from study version'
    for folder in ['cache','weights','results','logs','figures']:Path(folder).mkdir(exist_ok=True)
    xs=[];ms=[];audits=[]
    with zipfile.ZipFile(archive) as z:
        for sid in (range(501,516) if part=='development' else range(516,519)):
            with z.open('har70plus/%d.csv'%sid) as fp:x,m,audit=records(fp,sid)
            xs.append(x);ms.append(m);audits.append(audit)
    X=np.concatenate(xs);meta=pd.concat(ms,ignore_index=True)
    assert np.all(meta.start_row+99==meta.end_row) and not meta.duplicated(['subject','end_time']).any()
    assert ((meta.end_time-meta.start_time).dt.total_seconds()>0).all()
    if part=='development':
        old=pd.read_csv('checkpoint/results/windows.csv')
        assert np.array_equal(old[['subject','start_row','end_row']].values,meta[['subject','start_row','end_row']].values)
        assert (pd.to_datetime(old.decision_time,format='mixed')==meta.end_time).all()
        valid=meta[meta.subject>=513]
        assert len(meta)==18217 and len(valid)==3757
        prior=pd.read_csv('checkpoint/results/validation_windows.csv')
        assert np.array_equal(valid.target,prior.target) and np.array_equal(valid.mixed,prior.mixed)
        for cut in [506,509,512]:
            assert meta[meta.subject<=cut].end_time.max()<meta[meta.subject>cut].start_time.min()
    meta.to_csv('results/'+part+'_windows.csv',index=False)
    pd.DataFrame(audits).to_csv('results/'+part+'_audit.csv',index=False)
    np.save('cache/'+part+'.npy',X)
    np.savez('cache/'+part+'_ids.npz',sid=meta.subject.values,y=np.searchsorted(LABELS,meta.target))
    print(part,len(X),meta.start_time.min(),meta.end_time.max(),int(meta.mixed.sum()),flush=True)

def get(stage):
    arr=np.load('cache/development.npy',mmap_mode='r')
    a=np.load('cache/development_ids.npz')
    tr,va=SPLITS[stage]
    n=int((a['sid']<=tr).sum()); end=int((a['sid']<=va).sum())
    if stage=='test':
        return arr,a['y'],np.load('cache/test.npy',mmap_mode='r'),np.load('cache/test_ids.npz')['y']
    return arr[:n],a['y'][:n],arr[n:end],a['y'][n:end]
def scores(y,pred):
    cm=np.bincount(np.asarray(y,dtype=int)*7+np.asarray(pred,dtype=int),minlength=49).reshape(7,7)
    n=cm.sum(axis=1); k=cm.sum(axis=0); a=cm.diagonal()
    f1=2*a/np.maximum(n+k,1)
    return dict(n=len(y),accuracy=a.sum()/len(y),present=f1[n>0].mean(),fixed7=f1.mean(),
                balanced=(a[n>0]/n[n>0]).mean())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',default='data/har70.zip')
    prepare(p.parse_args().archive,'development')
