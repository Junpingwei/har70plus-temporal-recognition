"""Audit the two checkpoint classifiers. Reads only earlier development IDs."""
import argparse
from pathlib import Path
import zipfile
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

LABELS = [1,3,4,5,6,7,8]
NAMES = ['Walk', 'Shuffle', 'Upstairs', 'Downstairs', 'Stand', 'Sit', 'Lie']
MODELS = ['Majority','Forest']
p = argparse.ArgumentParser()
p.add_argument('--archive', type=Path, default=Path('data/har70.zip'))
p.add_argument('--out', type=Path, default=Path('results'))
args = p.parse_args()
out = args.out
def read(name):
    return pd.read_csv(out/(name+'.csv'))
def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.10g',na_rep='NA')

# Reconstruct annotation metadata using the exact non-overlapping window endpoints.
# No label-derived features are passed to either classifier.
pred, audit, windows = read('predictions'), read('audit'), read('windows')
assert set(pred.subject)=={513,514,515} and set(audit.subject)==set(range(501,516))
assert set(windows.subject)==set(range(501,516))
assert pd.to_datetime(audit.query('subject<513').end).max() < pd.to_datetime(audit.query('subject>=513').start).min()
assert len(windows)==18217 and len(pred)==3757
parts,counts = [],[]
with zipfile.ZipFile(args.archive) as z:
    for sid in range(501,516):
        w = windows[windows.subject==sid].reset_index(drop=True)
        with z.open(f'har70plus/{sid}.csv') as f:
            raw = pd.read_csv(f, usecols=['timestamp','label'])
        tm = pd.to_datetime(raw.timestamp).to_numpy('datetime64[ns]')
        lab = raw.label.to_numpy()
        gap = np.diff(tm)>np.timedelta64(40,'ms')
        segment = np.r_[0, gap.cumsum()]
        a, b = w.start_row.to_numpy(), w.end_row.to_numpy()
        assert (b-a==99).all() and (a[1:]>b[:-1]).all()
        assert (segment[a]==segment[b]).all()
        assert (pd.to_datetime(w.decision_time).to_numpy('datetime64[ns]')==tm[b]).all()
        assert (pd.to_datetime(w.start_time).to_numpy('datetime64[ns]')==tm[a]).all()
        for label,name in zip(LABELS,NAMES):
            counts.append([sid,label,name,(lab==label).sum(),(lab[b]==label).sum()])
        if sid<513:
            continue
        s = pred[pred.subject==sid].reset_index(drop=True)
        assert np.array_equal(s.target,lab[b])
        y = lab[a[:,None]+np.arange(100)]
        changes = (np.diff(y,axis=1)!=0)
        mixed = changes.any(1)
        assert mixed.sum()==int(audit.loc[audit.subject==sid,'mixed_windows'].iloc[0])
        # Internal switch between positions j-1 and j: j is the first sample of the new run.
        last = np.where(mixed,99-changes[:,::-1].argmax(1),0)
        elapsed = (tm[b]-tm[a+last])/np.timedelta64(1,'ms')
        bands = np.select([~mixed,elapsed<500,elapsed<1000],['pure','mixed_0_to_500ms','mixed_500_to_1000ms'],'mixed_1000ms_plus')
        # Endpoint changes are a separate between-window diagnostic.
        # Adjacency is denied across every gap and every discarded tail.
        adjacent = np.r_[False,(a[1:]==b[:-1]+1)&(segment[a[1:]]==segment[b[:-1]])]
        switched = adjacent & (lab[b]!=np.roll(lab[b],1))
        s['start_row'],s['end_row'],s['segment'] = a,b,segment[a]
        s['mixed'],s['n_changes'] = mixed,changes.sum(1)
        s['purity'] = (y==y[:,[-1]]).mean(1)
        s['ms_since_last_internal_change'] = np.where(mixed,elapsed,np.nan)
        s['band'] = bands
        s['endpoint'] = np.select([~adjacent,switched],['no_predecessor','changed'],'same')
        parts.append(s)
d = pd.concat(parts,ignore_index=True)
assert d[['subject','target']+MODELS].equals(pred)
save(d,'validation_windows')
save(pd.DataFrame(counts,columns=['subject','code','activity','raw_samples','windows']),'supports')
def score(s,model):
    if len(s)==0: return [0,0,0,np.nan,np.nan,np.nan,np.nan]
    target,guess = s.target,s[model]
    cls = np.unique(target)
    f = lambda labs: f1_score(target,guess,average='macro',labels=labs,zero_division=0)
    return [len(s),len(cls),int((target!=guess).sum()),(target==guess).mean(),(target!=guess).mean(),f(cls),f(LABELS)]
rows, perclass, conf, mistakes = [],[],[],[]
for sid,s in [('pooled',d),*d.groupby('subject')]:
    strata = {'all':s,'pure':s[~s.mixed],'mixed':s[s.mixed]}
    for band in ['mixed_0_to_500ms','mixed_500_to_1000ms','mixed_1000ms_plus']:
        strata[band]=s[s.band==band]
    for way in ['same','changed','no_predecessor']:
        strata['endpoint_'+way] = s[s.endpoint==way]
    for model in MODELS:
        for group,g in strata.items():
            rows.append([sid,model,group,*score(g,model)])
            cm = confusion_matrix(g.target,g[model],labels=LABELS) if len(g) else np.zeros((7,7),int)
            for i,label in enumerate(LABELS):
                tp = cm[i,i]
                n = cm[i].sum()
                k = cm[:,i].sum()
                rec = tp/n if n else np.nan
                prec = tp/k if k and n else np.nan
                f = 2*tp/(n+k) if n else np.nan
                perclass.append([sid,model,group,label,NAMES[i],n,k,tp,k-tp,prec,rec,f])
                for j,other in enumerate(LABELS):
                    conf.append([sid,model,group,label,other,cm[i,j],cm[i,j]/n if n else np.nan])
            mistakes.append([sid,model,group,len(g),int(cm[0,1]),int(cm[0].sum()),cm[0,1]/cm[0].sum() if cm[0].sum() else np.nan])
summary = pd.DataFrame(rows,columns=['subject','model','group','n','n_present','errors','accuracy','error_rate','f1_present','f1_fixed7'])
save(summary,'diagnostics')
save(pd.DataFrame(perclass,columns=['subject','model','group','code','activity','support','predicted','tp','fp','precision','recall','f1']),'per_class')
save(pd.DataFrame(conf,columns=['subject','model','group','true','predicted','count','row_fraction']),'confusion_long')
save(pd.DataFrame(mistakes,columns=['subject','model','group','n','walk_to_shuffle','true_walk','fraction_of_true_walk']),'walk_shuffle')
for m in MODELS:
    base=read('metrics').set_index('model').loc[m]
    _,_,_,acc,_,fp,f7 = score(d,m)
    assert np.isclose(acc,base.accuracy) and np.isclose(f7,base.macro_f1)
    assert np.isclose(fp*5,7*f7)
    assert np.array_equal(read(m+'_confusion').to_numpy()[:,1:],confusion_matrix(d.target,d[m],labels=LABELS))
assert d.mixed.sum()==388 and ((d.Forest!=d.target).sum()==782)
print(summary.query("model=='Forest' and (subject=='pooled' or group in ['all','pure','mixed'])").round(5).to_string(index=False))
print('Original checkpoint predictions SHA-256',hashlib.sha256((out/'predictions.csv').read_bytes()).hexdigest())

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
cm = confusion_matrix(d.target,d.Forest,labels=LABELS)
n = cm.sum(axis=1)
frac = np.divide(cm,n[:,None],out=np.full(cm.shape,np.nan),where=n[:,None]>0)
fig,ax=plt.subplots(figsize=(8.35,5.1))
palette=LinearSegmentedColormap.from_list('sea',['#f2f6f7','#70baaf','#00586b'])
palette.set_bad('#e0e4e7')
ax.imshow(frac,vmin=0,vmax=1,cmap=palette,aspect='auto')
for i in range(7):
    if n[i]==0:
        ax.text(3,i,'Unmeasured   /   no true endpoints',ha='center',va='center',color='#435365',fontsize=10)
        continue
    for j in range(7):
        v=frac[i,j]
        ax.text(j,i,('%.1f%%'%(100*v)) if v else '0',color='white' if v>.63 else ('#123345' if v else '#87989f'),ha='center',va='center',fontweight='bold' if v else 'normal')
ax.set_xticks(range(7),NAMES,fontsize=9.4)
ax.set_yticks(range(7),[f'{a}  ({b:,})' for a,b in zip(NAMES,n)])
ax.set_xticks(np.arange(-.5,7,1),minor=True)
ax.set_yticks(np.arange(-.5,7,1),minor=True)
ax.tick_params(which='both',length=0,pad=6)
for i in range(8):
    ax.axhline(i-.5,lw=1.5,color='white')
for j in range(8):
    for lo,hi in [(-.5,1.5),(3.5,6.5)]: ax.vlines(j-.5,lo,hi,lw=1.5,color='white')
ax.set(xlabel='Predicted activity',ylabel='True activity (window count)')
ax.set_title('Random forest   /   Validation subjects 513–515',loc='left',fontweight='bold',pad=12)
for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout()
for ext in ['pdf','png']: fig.savefig(out/('validation_confusion.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.6,3.65))
c=['#017a78','#c5552a']
for i,grp in enumerate(['pure','mixed']):
    subs=[513,514,515,'pooled']
    data=summary.query("model=='Forest' and group==@grp").set_index('subject').loc[subs]
    h=data.error_rate.to_numpy()*100
    bars=ax.bar(np.arange(4)+.19*(2*i-1),h,width=.35,color=c[i],label=grp.title())
    ax.bar_label(bars,labels=[f'{v:.1f}%\n({nn:,})' for v,nn in zip(h,data.n)],padding=4,fontsize=9)
ax.set_xticks(range(4),['513','514','515','Pooled'])
ax.set_ylim(0, min(115,max(summary.query("model=='Forest' and group in ['pure','mixed']").error_rate)*100+23))
ax.set_ylabel('Window error rate (%)')
ax.legend(loc='upper right',frameon=False,ncol=2)
ax.set_title('Validation errors by window type   /   Counts in parentheses',loc='left',fontweight='bold',fontsize=11.5,pad=10)
fig.tight_layout()
for ext in ['pdf','png']: fig.savefig(out/('validation_mixed.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)
