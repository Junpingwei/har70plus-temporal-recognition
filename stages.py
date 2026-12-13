"""Save all arms side-by-side. Freeze the experiment before refitting or scoring."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import sys,json,time,platform,argparse
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,torch,sklearn
from nets import DEEP, new_model,inputs,infer
from data import get,sha,LABELS,SEEDS,savejson,prepare,SPLITS,scores
import classic
from joblib import load

CONFIG=['protocol.json','data.py','nets.py','classic.py','stages.py','results/selected.json']
def now():return datetime.now(timezone.utc).isoformat()
def write_forward():
    selected=json.load(open('results/selected.json'))['epochs']
    for stage in ['forward1','forward2']:
        p=pd.read_csv(f'results/{stage}_classic.csv')
        for name in DEEP:
            for seed in SEEDS:
                f=f'cache/{stage}_{name}_{seed}_e{selected[name]}.npy'
                p[name+'_'+str(seed)]=LABELS[np.load(f)]
        p.to_csv(f'results/{stage}_predictions.csv',index=False)
def score_net(job):
    stage,name,seed=job
    fitstage='validation' if stage=='validation' else 'refit'
    weight=Path('weights')/f'{fitstage}_{name}_{seed}.pt'
    ck=torch.load(weight,map_location='cpu',weights_only=True)
    assert (ck['stage'],ck['seed'],ck['name'])==(fitstage,seed,name)
    assert ck['epochs']==json.load(open('results/selected.json'))['epochs'][name]
    model=new_model(name,seed)
    model.load_state_dict(ck['state']);model.eval()
    _,_,xraw,yv=get(stage)
    x=inputs(xraw,ck['mu'].numpy(),ck['sd'].numpy())
    clean=infer(model,x)
    if stage=='validation':
        original=np.load(f'cache/validation_{name}_{seed}_observed.npy')
        assert np.array_equal(original,clean.argmax(1))
        if name!='LSTM':
            with torch.no_grad():
                np.testing.assert_allclose(model(x[:16]).numpy(),model(x[:16],full=True).numpy(),atol=3e-5,rtol=1e-5)
    # One independent permutation per window, shared by all models and seeds.
    rng=np.random.default_rng(4380)
    orders=rng.permuted(np.broadcast_to(np.arange(99),(len(x),99)),axis=1)
    shuffled=x.clone()
    shuffled[:,:99]=x[torch.arange(len(x))[:,None],torch.from_numpy(orders)]
    assert torch.equal(x[:,-1],shuffled[:,-1])
    perm=infer(model,shuffled)
    diff=float(np.abs(clean-perm).max())
    assert np.isfinite(clean).all() and np.isfinite(perm).all()
    if name=='NoPE' and diff>1e-4:raise ValueError('NoPE invariance check failed')
    return name,seed,clean,perm,diff

def assemble(stage,workers):
    import multiprocessing as mp
    p=pd.read_csv(f'results/{stage}_classic.csv')
    jobs=[(stage,n,s) for n in DEEP for s in SEEDS]
    method='fork' if sys.platform.startswith('linux') else 'spawn'
    checks=[];logits={}
    with mp.get_context(method).Pool(min(workers,len(jobs))) as pool:
        for name,seed,a,b,diff in pool.map(score_net,jobs,chunksize=1):
            key=f'{name}_{seed}'
            p[key]=LABELS[a.argmax(1)]
            p[key+'_perm']=LABELS[b.argmax(1)]
            logits[key]=a;logits[key+'_perm']=b
            checks.append(dict(model=name,seed=seed,max_abs_logit_change=diff,
                     prediction_flips=int((a.argmax(1)!=b.argmax(1)).sum())))
    np.savez_compressed('results/'+stage+'_logits.npz',**logits)
    p.to_csv(f'results/{stage}_predictions.csv',index=False)
    pd.DataFrame(checks).to_csv('results/'+stage+'_permutation_checks.csv',index=False)
    print(stage,len(p),'endpoints. Stress test recorded.',flush=True)

def freeze():
    for stage in ['validation','forward1','forward2']:
        assert Path(f'results/{stage}_predictions.csv').is_file()
    assert not Path('results/test_windows.csv').exists(), 'Use a fresh run directory'
    savejson('results/frozen.json',dict(utc=now(),python=platform.python_version(),torch=str(torch.__version__),
        numpy=np.__version__,sklearn=sklearn.__version__,pandas=pd.__version__,
        inputs={f:sha(f) for f in CONFIG},epochs=json.load(open('results/selected.json'))['epochs'],
        test_people=[516,517,518],n_windows_development=18217,refit_ids=list(range(501,516))))
    print('Frozen',Path('results/frozen.json').read_text(),flush=True)
def final(archive,workers):
    frozen=json.load(open('results/frozen.json'))
    assert all(sha(k)==v for k,v in frozen['inputs'].items())
    assert not Path('results/test_predictions.csv').exists(),'Final outputs already exist'
    models=[Path('weights')/f'refit_{n}_{s}.pt' for n in DEEP for s in SEEDS]+[Path('cache/forests.joblib')]
    assert all(f.exists() for f in models)
    savejson('results/refit_manifest.json',dict(utc_before_test=now(),sha256={str(f):sha(f) for f in models}))
    prepare(archive,'test')
    dev=pd.read_csv('results/development_audit.csv')
    held=pd.read_csv('results/test_audit.csv')
    dmax=pd.to_datetime(dev['last'],format='mixed').max()
    tmin=pd.to_datetime(held['first'],format='mixed').min()
    assert dmax<tmin, f'Test period not strictly later: {dmax} and {tmin}'
    assert set(held.subject)=={516,517,518} and not (set(held.subject)&set(dev.subject))
    classic.predict_set('test',load('cache/forests.joblib'))
    assemble('test',workers)
    savejson('results/test_receipt.json',dict(end_utc=now(),last_training_timestamp=str(dmax),
      first_evaluation_timestamp=str(tmin),sha256={str(f):sha(f) for f in sorted(Path('results').glob('test*')) if f.is_file() and f.name!='test_receipt.json'}))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['validation','freeze','test'])
    a.add_argument('--workers',type=int,default=4)
    a.add_argument('--archive',default='data/har70.zip')
    p=a.parse_args()
    if p.action=='validation':
        write_forward();assemble('validation',p.workers)
    elif p.action=='freeze':freeze()
    else:final(p.archive,p.workers)
