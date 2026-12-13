"""Generate analysis tables from saved predictions. No model fits or raw data access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from data import LABELS,NAMES,SEEDS,SPLITS,scores
RES=Path('results')
METHODS=['Majority','RF','RF_recent','LSTM','Transformer','NoPE']
DEEP=METHODS[3:]
COMMON=['accuracy','fixed7','present','balanced','error']
DURS=[25,50,100,200,400]

def write(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(RES/(name+'.csv'),index=False,float_format='%.10g',na_rep='NA')
    return df
def ids(s):
    value=np.asarray(s)
    assert np.isin(value,LABELS).all()
    return np.searchsorted(LABELS,value)
def aggregate(frame,keys,values):
    avg=frame.groupby(keys,sort=False,dropna=False)[values].mean()
    sd=frame.groupby(keys,sort=False,dropna=False)[values].std()
    return avg.join(sd.add_suffix('_seed_sd')).reset_index()
def per_class(y,p,base,out,cmrows):
    cm=np.bincount(7*y+p,minlength=49).reshape(7,7)
    for j,label in enumerate(LABELS):
        n=cm[j].sum(); pred=cm[:,j].sum();tp=cm[j,j]
        out.append(dict(**base,code=label,activity=NAMES[j],support=int(n),predicted=int(pred),
                    tp=int(tp),fp=int(pred-tp),fn=int(n-tp),
                    precision=tp/pred if n and pred else np.nan,recall=tp/n if n else np.nan,
                    f1=2*tp/(n+pred) if n else np.nan))
        if base['group']=='all' and base['who']=='pooled':
            for k,v in enumerate(cm[j]):
                cmrows.append(dict(**base,truth=label,prediction=LABELS[k],count=v,
                                   fraction=v/n if n else np.nan))
def region_masks(m,full=False):
    masks={'all':np.ones(len(m),bool),'pure':m.mixed.to_numpy()==0,'mixed':m.mixed.to_numpy()==1}
    if full:
        masks.update({tag:(m.endpoint_change.to_numpy()==code) for tag,code in [('first',-1),('repeat',0),('changed',1)]})
        age=m.ms_since_switch.to_numpy()
        for tag,lo,hi in [('0-0.5',0,500),('0.5-1',500,1000),('1-2',1000,2000),('2-4',2000,4000),('4-8',4000,8000),('8+',8000,np.inf)]:
            masks['after_'+tag]=(age>=lo)&(age<hi)
        masks['left_censored']=np.isnan(age)
    return masks
def events(m):
    # Only the first three endpoint decisions of an observed bout with >=3 decisions.
    # The truth at later decisions is used here solely to define a retrospective evaluation subset.
    good=m[m.onset_row>=0]
    bouts=[]
    for _,b in good.groupby(['subject','segment','onset_row'],sort=False):
        if len(b)<3:continue
        ii=b.index.to_numpy()[:3]
        assert np.diff(ii).tolist()==[1,1] and b.target.nunique()==1
        assert (b.ms_since_switch>=0).all()
        bouts.append(ii)
    return np.array(bouts,dtype=int).reshape(-1,3)
def phase_meta(stage):
    part='test' if stage=='test' else 'development'
    m=pd.read_csv(RES/(part+'_windows.csv'))
    lo,hi=SPLITS[stage]
    return m[(m.subject>lo)&(m.subject<=hi)].reset_index(drop=True)
def checks(st,meta,pp):
    assert np.array_equal(meta[['subject','end_row','target']].values,pp[['subject','end_row','target']].values)
    assert not pp.isna().any().any()
    assert not meta.duplicated(['subject','end_row']).any()
def main():
    rows=[]; cls=[]; cms=[]; eventrows=[]; deltas=[]; hist=[]; curves=[]; validation=[]; supports=[]
    for stage in SPLITS:
        pp=pd.read_csv(RES/(stage+'_predictions.csv'))
        meta=phase_meta(stage);checks(stage,meta,pp)
        y=ids(meta.target)
        subjects=np.unique(meta.subject)
        masks={'pooled':np.ones(len(meta),bool),**{str(q):meta.subject.to_numpy()==q for q in subjects}}
        full=stage in ['validation','test']
        bout_idx=events(meta) if full else None
        for who,mask in masks.items():
            for j,k in enumerate(LABELS):
                supports.append(dict(stage=stage,who=who,activity=NAMES[j],label=k,
                                     n=int(((y==j)&mask).sum()),mixed=int(((y==j)&mask&(meta.mixed.to_numpy()==1)).sum())))
        for model in METHODS:
            for seed in (SEEDS if model in DEEP else [42 if model!='Majority' else 0]):
                col=model+'_'+str(seed) if model in DEEP else model
                for perturb in (['original','permuted'] if full and model in DEEP else ['original']):
                    p=ids(pp[col+('_perm' if perturb=='permuted' else '')])
                    key=dict(stage=stage,method=model,seed=seed,input=perturb)
                    for who,mask in masks.items():
                        for group,condition in region_masks(meta,full).items():
                            idx=mask&condition
                            base=dict(**key,who=who,group=group)
                            if not idx.any():
                                rows.append(dict(**base,n=0,supported=0,errors=0,**{k:np.nan for k in COMMON}))
                                continue
                            yt=y[idx];pr=p[idx];s=scores(yt,pr)
                            rows.append(dict(**base,**s,errors=int((yt!=pr).sum()),error=1-s['accuracy'],supported=len(np.unique(yt))))
                            if group in ['all','pure','mixed'] and perturb=='original':
                                per_class(yt,pr,base,cls,cms)
                        if full and perturb=='original':
                            ii=bout_idx[mask[bout_idx[:,0]]]
                            if len(ii):
                                correct=(p[ii]==y[ii])
                                hit=correct.any(1)
                                delays=meta.ms_since_switch.values[ii][np.arange(len(ii)),correct.argmax(1)]
                                eventrows.append(dict(**key,who=who,bouts=len(ii),
                                    first=correct[:,0].mean(),second=correct[:,1].mean(),third=correct[:,2].mean(),
                                    ever_by_second=correct[:,:2].any(1).mean(),ever_by_third=hit.mean(),
                                    missed_all=int((~hit).sum()),observed_median_ms=np.median(delays[hit]) if hit.any() else np.nan))
                    if perturb=='original' and model in DEEP+['RF_recent']:
                        ref=ids(pp.RF)
                        for label,idx in [*masks.items(),*[('omit_'+str(k),meta.subject.to_numpy()!=k) for k in subjects]]:
                            sm=scores(y[idx],p[idx]);sb=scores(y[idx],ref[idx])
                            deltas.append(dict(stage=stage,method=model,seed=seed,who=label,n=int(idx.sum()),
                                 **{'delta_'+k:sm[k]-sb[k] for k in ['fixed7','accuracy','present','balanced']}))
        if full:
            h=pd.read_csv(RES/(stage+'_history_predictions.csv'))
            sub=meta[meta.window%4==3]
            assert np.array_equal(h[['subject','end_row','target']].values,sub[['subject','end_row','target']].values)
            for w in DURS:
                for who in masks:
                    d=h if who=='pooled' else h[h.subject==int(who)]
                    s=scores(ids(d.target),ids(d[f'samples_{w}']))
                    hist.append(dict(stage=stage,who=who,seconds=w/50,**s))
    for phase in ['forward1','forward2','validation','refit']:
        for model in DEEP:
            for seed in SEEDS:
                log=json.load(open(f'logs/{phase}_{model}_{seed}.json'))
                for v in log['history']:
                    curves.append(dict(stage=phase,method=model,seed=seed,n_train=log['n_train'],parameters=log['params'],**v))
    training=write(curves,'training_by_epoch')
    choose=training[training.stage.str.startswith('forward')&training.fixed7.notna()]
    candidate=aggregate(choose,['method','epoch'],['fixed7','present','accuracy'])
    candidate.rename(columns={k:k.replace('_seed_sd','_fold_seed_sd') for k in candidate},inplace=True)
    write(candidate,'selection_grid')
    table=write(rows,'scores_by_run')
    avg=aggregate(table,['stage','method','input','who','group'],['n','supported','errors']+COMMON)
    write(avg,'mean_scores')
    leaderboard=avg.query('input=="original" and who=="pooled" and group=="all"').copy()
    write(leaderboard,'leaderboard')
    person=avg.query('input=="original" and who!="pooled" and group=="all"').copy()
    write(person,'participants')
    write(person.groupby(['stage','method'],sort=False)[COMMON].mean().reset_index(),'equal_person')
    write(avg.query('input=="original" and who=="pooled" and group in ["pure","mixed","repeat","changed","first"]'),'transition')
    write(avg.query('input=="original" and who=="pooled" and group.str.startswith("after_")',engine='python'),'time_since_change')
    classes=write(cls,'per_class_by_run')
    cls_avg=aggregate(classes,['stage','method','who','group','code','activity'],['support','predicted','tp','fp','fn','precision','recall','f1'])
    write(cls_avg,'per_class')
    write(cms,'confusion_by_run')
    write(supports,'supports')
    write(hist,'history')
    ev=write(eventrows,'sustained_by_run')
    write(aggregate(ev,['stage','method','who'],['bouts','first','second','third','ever_by_second','ever_by_third','missed_all','observed_median_ms']),'sustained')
    dd=write(deltas,'paired_by_run')
    write(aggregate(dd,['stage','method','who'],['n','delta_fixed7','delta_present','delta_accuracy','delta_balanced']),'paired')
    ct=avg.query('who=="pooled" and group in ["all","mixed","pure"] and stage in ["test","validation"] and method in @DEEP')
    pivot=ct.pivot(index=['stage','method','group'],columns='input',values=['accuracy','fixed7','present'])
    pivot.columns=['_'.join(t) for t in pivot.columns]
    for k in ['fixed7','accuracy','present']:pivot[k+'_loss']=pivot[k+'_original']-pivot[k+'_permuted']
    write(pivot.reset_index(),'permutation')
    print(leaderboard[['stage','method','n','accuracy','fixed7','present','balanced','fixed7_seed_sd']].round(5).to_string(index=False))
if __name__=='__main__':main()
