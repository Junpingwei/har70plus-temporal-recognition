"""Independent scoring and protocol checks on the saved predictions."""
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
import json,sys
from data import LABELS,SPLITS,SEEDS,sha,savejson
from analyze import phase_meta,checks,METHODS,DEEP,DURS
R=Path('results')
def baseline():
    p=pd.read_csv(R/'validation_classic.csv')
    archived=pd.read_csv('checkpoint/results/predictions.csv')
    assert np.array_equal(p[['subject','target','Majority','RF']].values,archived[['subject','target','Majority','Forest']].values)
    m=phase_meta('validation')
    checks('validation',m,p)
    diff=m.target.to_numpy()!=p.RF.to_numpy()
    assert diff.sum()==782 and diff[m.mixed==1].sum()==256 and m.mixed.sum()==388
    e=m.iloc[0]
    assert (e.subject,e.start_row,e.end_row,e.target)==(513,0,99,3)
    assert e.end_time=='2021-05-21 11:11:44.159'
    assert set(p.target)=={1,3,6,7,8}
    f=f1_score(p.target,p.RF,labels=LABELS,average='macro',zero_division=0)
    s=f1_score(p.target,p.RF,labels=np.unique(p.target),average='macro',zero_division=0)
    assert np.isclose(f,.5147837095964655) and np.isclose(f*7,s*5)
    for stage in ['forward1','forward2','validation']:
        data=pd.read_csv(R/(stage+'_classic.csv'))
        checks(stage,phase_meta(stage),data)
    print('All 3,757 original baseline predictions reproduced. Validation counts and first endpoint agree.')
def select_check():
    s=json.loads((R/'selected.json').read_text())
    a={}
    for name in DEEP:
        curves=[]
        for split in ['forward1','forward2']:
            for seed in SEEDS:
                records=json.load(open('logs/%s_%s_%s.json'%(split,name,seed)))
                assert len(records['history'])==20
                vals=[v['fixed7'] for v in records['history'] if v['epoch'] in [5,10,15,20]]
                curves.append(vals)
        a[name]=np.mean(curves,axis=0)
        np.testing.assert_allclose(a[name],s['mean_fixed7'][name])
    assert s['epochs']['LSTM']==5+np.argmax(a['LSTM'])*5
    assert s['epochs']['Transformer']==s['epochs']['NoPE']==5+np.argmax(a['Transformer']+a['NoPE'])*5
    for stage in ['validation','forward1','forward2']:
        d=pd.read_csv(R/(stage+'_predictions.csv'));m=phase_meta(stage)
        checks(stage,m,d)
        for n in DEEP:
            for seed in SEEDS:
                trace=json.load(open('logs/%s_%s_%s.json'%(stage,n,seed)))
                value=f1_score(d.target,d[f'{n}_{seed}'],labels=LABELS,average='macro',zero_division=0)
                assert np.isclose(trace['history'][s['epochs'][n]-1]['fixed7'],value)
    print('Epoch selection, paired controls and saved predictions checked.')
def all_check():
    baseline();select_check()
    frozen=json.load(open(R/'frozen.json'))
    manifest=json.load(open(R/'refit_manifest.json'))
    receipt=json.load(open(R/'test_receipt.json'))
    assert frozen['utc']<=manifest['utc_before_test']<=receipt['end_utc']
    for file,digest in {**frozen['inputs'],**receipt['sha256']}.items():assert sha(file)==digest,file
    for file,digest in manifest['sha256'].items():
        if file.endswith('.joblib') and not Path(file).exists():continue
        assert sha(file)==digest,file
    all_a=pd.concat([pd.read_csv(R/(z+'_audit.csv')) for z in ['development','test']])
    assert len(all_a)==18 and all_a.subject.nunique()==18
    assert (all_a.rows==100*all_a.windows+all_a.tail_rows).all()
    assert all_a['rows'].sum()==2259597
    for stage,(lo,hi) in SPLITS.items():
        assert all_a[all_a.subject<=lo]['last'].max()<all_a[(all_a.subject>lo)&(all_a.subject<=hi)]['first'].min()
    s=pd.read_csv(R/'scores_by_run.csv',keep_default_na=False,na_values=['NA'])
    tab=pd.read_csv(R/'leaderboard.csv')
    count=0
    for stage in SPLITS:
        m=phase_meta(stage)
        pred=pd.read_csv(R/(stage+'_predictions.csv'))
        checks(stage,m,pred)
        assert (m.end_row-m.start_row==99).all()
        assert ((m.groupby(['subject','segment']).start_row.diff().dropna()==100)).all()
        assert (m[['mixed','n_changes']].to_numpy()[:,0]==(m.n_changes>0).to_numpy()).all()
        has=(stage in ['validation','test'])
        if has:
            logits=np.load(R/(stage+'_logits.npz'))
            assert len(logits.files)==18
            for key in logits.files:
                assert np.array_equal(pred[key],LABELS[logits[key].argmax(1)])
            ncheck=pd.read_csv(R/(stage+'_permutation_checks.csv')).query("model=='NoPE'")
            assert ncheck.max_abs_logit_change.max()<1e-4
            h=pd.read_csv(R/(stage+'_history_predictions.csv'))
            assert (np.array_equal(h.end_row,m[m.window%4==3].end_row))
            assert (np.array_equal(h.target,m[m.window%4==3].target))
            assert np.isin(h[[f'samples_{n}' for n in DURS]],LABELS).all()
            for n in DURS:
                t=pd.read_csv(R/'history.csv')
                target=t[(t.stage==stage)&(t.who=='pooled')&(t.seconds==n/50)].fixed7.item()
                assert np.isclose(f1_score(h.target,h['samples_'+str(n)],average='macro',labels=LABELS,zero_division=0),target)
        for name in METHODS:
            actual=[]
            for seed in SEEDS if name in DEEP else [42 if name!='Majority' else 0]:
                col=name+'_'+str(seed) if name in DEEP else name
                for cond in (['original','permuted'] if has and name in DEEP else ['original']):
                    guess=pred[col+('_perm' if cond=='permuted' else '')].to_numpy()
                    group=s[(s.stage==stage)&(s.method==name)&(s.seed==seed)&(s.input==cond)]
                    for who,d in [('pooled',m),*[(str(i),g) for i,g in m.groupby('subject')]]:
                        for sl,subset in [('all',d),('mixed',d[d.mixed==1]),('pure',d[d.mixed==0])]:
                            q=group[(group.who==who)&(group.group==sl)].iloc[0]
                            assert len(subset)==q.n
                            if not len(subset):continue
                            yy=subset.target.to_numpy();pp=guess[subset.index]
                            acc=accuracy_score(yy,pp)
                            f7=f1_score(yy,pp,labels=LABELS,average='macro',zero_division=0)
                            fp=f1_score(yy,pp,labels=np.unique(yy),average='macro',zero_division=0)
                            assert np.isclose(f7*7,fp*len(np.unique(yy)))
                            np.testing.assert_allclose([acc,fp,f7],[q.accuracy,q.present,q.fixed7],atol=1e-9)
                            if who=='pooled' and sl=='all' and cond=='original':actual.append([acc,fp,f7])
                            count+=1
            np.testing.assert_allclose(np.mean(actual,axis=0),tab[(tab.stage==stage)&(tab.method==name)][['accuracy','present','fixed7']].values[0],atol=1e-9)
    a=pd.read_csv(R/'per_class.csv')
    assert a.loc[a.support==0,['recall','precision','f1']].isna().all().all()
    print('Independent sklearn comparisons:',count,'triples. All checks passed.')
    savejson('results/verification.json',dict(status='PASS',independently_rescored_metric_triples=count,
        participants=int(len(all_a)),raw_rows=int(all_a.rows.sum()),windows=int(all_a.windows.sum()),gaps=int(all_a.gaps.sum()),
        matched_original_predictions=3757,chronology='PASS',no_pe_invariance='PASS',checkpoint_selection='PASS',
        exact_ordered_endpoints='PASS',absent_class_display='NA',frozen_configuration_hashes='PASS'))
if __name__=='__main__':
    if sys.argv[1]=='baseline':baseline()
    elif sys.argv[1]=='validation':baseline();select_check()
    else:all_check()
