"""Models and deterministic CPU training. Only the final output token is scored."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import math, time, json, sys
from pathlib import Path
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from data import SEEDS, get, scores, savejson, sha

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
DEEP=['LSTM','Transformer','NoPE']
class LastLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.LSTM(6,64,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(64,7))
    def forward(self,x):
        h=self.cell(x)[0]
        return self.head(h[:,-1])

class Block(nn.Module):
    """Pre-LN block. In layer 2, compute only the query whose output is used."""
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(32)
        self.qkv=nn.Linear(32,96)
        self.output=nn.Sequential(nn.Linear(32,32),nn.Dropout(.1))
        self.n2=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.Dropout(.1))
    def forward(self,x,last_only=False):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).view(b,t,3,4,8).permute(2,0,3,1,4).unbind()
        if last_only:
            q=q[:,:,-1:]
            x=x[:,-1:]
        z=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
        x=x+self.output(z.transpose(1,2).reshape(b,-1,32))
        return x+self.ff(self.n2(x))

class Encoder(nn.Module):
    def __init__(self,position):
        super().__init__()
        self.embed=nn.Linear(6,32)
        self.block1=Block()
        self.block2=Block()
        self.final=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,7))
        pe=torch.zeros(100,32)
        angle=torch.arange(100)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,32,2)/32)
        if position:
            pe[:,0::2]=angle.sin()
            pe[:,1::2]=angle.cos()
        self.register_buffer('position',pe)
    def forward(self,x,full=False):
        x=self.embed(x)+self.position[-x.size(1):]
        x=self.block1(x)
        x=self.block2(x,last_only=not full)
        return self.final(x[:,-1])

def new_model(name,seed):
    torch.manual_seed(seed)
    return LastLSTM() if name=='LSTM' else Encoder(name=='Transformer')
@torch.no_grad()
def infer(model,x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(128)]).numpy()

def inputs(x,mu,sd):
    return torch.from_numpy(((x-mu)/sd).astype(np.float32))

def fit(job):
    stage,name,seed,epochs=job
    folder=Path('weights' if stage in ['validation','refit'] else 'cache')
    key=f'{stage}_{name}_{seed}'
    metrics=Path('logs')/(key+'.json')
    if metrics.is_file() and (folder/(key+'.pt')).is_file():
        history=json.loads(metrics.read_text())
        if history['epochs']==epochs:return key
    x,y,xv,yv=get('validation' if stage=='refit' else stage)
    if stage=='refit':
        x=np.load('cache/development.npy',mmap_mode='r')
        y=np.load('cache/development_ids.npz')['y']
    tic=time.monotonic()
    mu=x.mean((0,1));sd=x.std((0,1))
    assert np.all(sd>0)
    cnt=np.bincount(y,minlength=7);assert np.all(cnt>0)
    weight=cnt**(-.5);weight/=weight.mean()
    class_weights=torch.tensor(weight,dtype=torch.float32)
    x=inputs(x,mu,sd);y=torch.from_numpy(y.copy()).long()
    if stage!='refit':xv=inputs(xv,mu,sd)
    model=new_model(name,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    g=torch.Generator().manual_seed(1000+seed)
    trace=[]
    print('START',key,'epochs',epochs,flush=True)
    for ep in range(1,epochs+1):
        model.train()
        loss_sum=0.;weights=0.
        for idx in torch.randperm(len(x),generator=g).split(128):
            opt.zero_grad(set_to_none=True)
            pred=model(x[idx])
            loss=F.cross_entropy(pred,y[idx],weight=class_weights)
            loss.backward()
            opt.step()
            denom=float(class_weights[y[idx]].sum())
            weights+=denom;loss_sum+=float(loss.detach())*denom
        assert np.isfinite(loss_sum)
        row=dict(epoch=ep,weighted_loss=loss_sum/weights)
        if stage!='refit' and (ep%5==0 or ep==epochs):
            prediction=infer(model,xv).argmax(axis=1)
            row.update(scores(yv,prediction))
            if stage.startswith('forward'):
                np.save('cache/'+key+'_e'+str(ep)+'.npy',prediction)
            else:
                np.save('cache/'+key+'_observed.npy',prediction)
        trace.append(row)
        print(key,ep,round(row['weighted_loss'],5),round(row.get('fixed7',0.),5),
              round(time.monotonic()-tic,1),flush=True)
    torch.save(dict(state=model.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd),
                    name=name,seed=seed,stage=stage,epochs=epochs),folder/(key+'.pt'))
    savejson(metrics,dict(stage=stage,name=name,seed=seed,epochs=epochs,n_train=len(x),
            class_counts=cnt.tolist(),class_weights=weight.tolist(),mu=mu.tolist(),sd=sd.tolist(),
            params=sum(p.numel() for p in model.parameters()),history=trace,torch=str(torch.__version__)))
    return key

def train_many(jobs,workers):
    # Each job creates its own torch RNG and batch generator. Use fork before any model computation.
    import multiprocessing as mp
    method='fork' if sys.platform.startswith('linux') else 'spawn'
    with mp.get_context(method).Pool(workers) as pool:
        for key in pool.imap_unordered(fit,jobs,chunksize=1):print('FINISHED',key,flush=True)
def tune(workers):
    jobs=[(split,name,seed,20) for split in ['forward2','forward1'] for name in DEEP for seed in SEEDS]
    train_many(jobs,workers)
    means={}
    for name in DEEP:
        vals=[]
        for split in ['forward1','forward2']:
            for seed in SEEDS:
                js=json.loads(Path(f'logs/{split}_{name}_{seed}.json').read_text())
                vals.append([r['fixed7'] for r in js['history'] if 'fixed7' in r])
        means[name]=np.mean(vals,axis=0)
    shared=(means['Transformer']+means['NoPE'])/2
    selected={name:int(5*(1+np.argmax(means[name] if name=='LSTM' else shared))) for name in DEEP}
    savejson('results/selected.json',dict(epochs=selected,candidates=[5,10,15,20],
             mean_fixed7={k:j.tolist() for k,j in means.items()},paired_transformer_mean=shared.tolist()))
    print('Selected epochs',selected,flush=True)
def refit(stage,workers):
    if stage=='refit':assert Path('results/frozen.json').is_file()
    epochs=json.loads(Path('results/selected.json').read_text())['epochs']
    train_many([(stage,n,s,epochs[n]) for n in DEEP for s in SEEDS],workers)
if __name__=='__main__':
    action=sys.argv[1];workers=int(sys.argv[2])
    if action=='tune': tune(workers)
    elif action in ['validation','refit']: refit(action,workers)
    else: raise ValueError(action)
