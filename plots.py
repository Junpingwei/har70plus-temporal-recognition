"""Regenerate all main and diagnostic plots from CSVs. No test refit."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from analyze import METHODS,DEEP
from data import LABELS, NAMES
R=Path('results');F=Path('figures');F.mkdir(exist_ok=True)
def table(n):return pd.read_csv(R/(n+'.csv'))
navy='#183247';teal='#00756F';amber='#BF5029';blue='#40698F';purple='#755AA2';muted='#647887';grid='#DEE6E8'
col={'RF':blue,'RF_recent':'#7B8F34','LSTM':purple,'Transformer':teal,'NoPE':amber,'Majority':muted}
label={'RF':'RF','RF_recent':'RF + recent','LSTM':'LSTM','Transformer':'Transformer','NoPE':'No positions','Majority':'Majority'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':grid,'axes.labelcolor':navy,
 'axes.titlecolor':navy,'axes.titleweight':'bold','axes.titlesize':11,'axes.titlelocation':'left','axes.titlepad':10,
 'xtick.color':navy,'ytick.color':navy,'text.color':navy,'axes.axisbelow':True,
 'legend.frameon':False,'legend.fontsize':9.5,'xtick.major.size':0,'ytick.major.size':0,
 'xtick.major.pad':6,'ytick.major.pad':6,'grid.color':grid,'grid.linewidth':.7})
def finish(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(F/(name+'.'+ext),dpi=220,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)
def panel(w=10.2,h=3.5,ratio=(1,1)):
    return plt.subplots(1,2,figsize=(w,h),gridspec_kw={'width_ratios':ratio},layout='constrained')
def legend(items):
    return [Line2D([],[],color=k,marker='o',lw=2,markersize=5,label=v) for k,v in items]
def mainfig():
    results=table('scores_by_run')
    df=results.query("stage=='test' and group=='all' and who=='pooled' and input=='original'")
    fig,(a,b)=panel(10.5,3.48,(1.1,1))
    for j,n in enumerate(METHODS):
        v=df[df.method==n].fixed7.values
        a.hlines(j,0,v.mean(),lw=3,color=col[n],alpha=.32)
        a.scatter(v,np.full(len(v),j),s=27,c=col[n],alpha=.6)
        a.scatter(v.mean(),j,marker='D',s=57,edgecolor='white',color=col[n],zorder=3)
        a.text(1.00,j,f'{v.mean():.3f}',ha='right',va='center',weight='bold',color=col[n])
    a.set(yticks=range(6),yticklabels=[label[n] for n in METHODS],ylim=(5.55,-.55),xlim=(0,1.01),
          xticks=[0,.2,.4,.6,.8],xlabel='Fixed-seven macro-F1')
    a.grid(axis='x');a.set_title('A   Pooled held-out scores')
    paired=table('paired_by_run').query("stage=='test' and method=='Transformer'")
    ids=['516','517','518','pooled']
    d=paired[paired.who.isin(ids)].delta_fixed7
    lo=min(0,d.min());hi=max(0,d.max());span=max(.015,hi-lo)
    for j,person in enumerate(ids):
        z=paired[paired.who==person].sort_values('seed').delta_fixed7.to_numpy()
        b.hlines(j,z.min(),z.max(),color=muted,lw=1.8)
        b.scatter(z,np.array([j-.09,j,j+.09]),color=blue,s=21)
        b.scatter(z.mean(),j,marker='D',edgecolors='white',s=78,c=teal if j<3 else amber,zorder=4)
        b.text(hi+.34*span,j,f'{z.mean():+.3f}',va='center',ha='right',weight='bold',color=teal if j<3 else amber)
    b.axvline(0,c=navy,ls='--',lw=1,ymax=.83,zorder=0);b.axhline(2.5,color=grid,lw=1)
    b.set(ylim=(3.55,-.55),xlim=(lo-.08*span,hi+.36*span),yticks=range(4),yticklabels=['516','517','518','Pooled'],
          xlabel='Difference in fixed-seven macro-F1')
    b.set_xticks(np.arange(np.ceil((lo-.08*span)*10),np.floor((hi+.12*span)*10)+1)/10);b.set_title('B   Transformer minus RF')
    b.legend(handles=[Line2D([],[],color=blue,marker='o',lw=0,ms=5,label='Training seed'),
               Line2D([],[],color=teal,marker='D',lw=0,ms=6,label='Mean')],ncol=2,loc='upper left',bbox_to_anchor=(0,1.02))
    b.set_ylim(3.57,-1.05)
    finish(fig,'01_primary')
def transitions():
    df=table('mean_scores').query("stage=='test' and input=='original' and who=='pooled'")
    fig,(a,b)=panel(10.5,3.65,(1.03,1))
    ns=METHODS[1:]
    for j,(tag,title,c) in enumerate([('pure','Single label',teal),('mixed','Mixed',amber)]):
        s=df[df.group==tag].set_index('method').loc[ns]
        y=100*s.error.to_numpy()
        bars=a.barh(np.arange(len(ns))+(j-.5)*.35,y,height=.32,color=c,label=f'{title} ({s.n.iloc[0]:,.0f})')
        a.bar_label(bars,padding=4,fmt='%.1f',fontsize=9)
    a.set(yticks=range(len(ns)),yticklabels=[label[n] for n in ns],xlabel='Window error (%)',xlim=(0,106),ylim=(4.55,-1.16))
    a.grid(axis='x');a.legend(ncol=2,loc='upper left',fontsize=8.6,handlelength=1.15);a.set_title('A   Errors by window composition')
    bins=['0-0.5','0.5-1','1-2','2-4','4-8','8+']
    for n in ['RF','RF_recent','LSTM','Transformer']:
        s=df[df.method==n].set_index('group').loc[['after_'+q for q in bins]]
        b.plot(np.arange(6),100*s.error,marker='o',label=label[n],color=col[n],lw=2,ms=5)
    b.set(xticks=range(6),xticklabels=[f'{z}\n({cnt:,.0f})' for z,cnt in zip(bins,s.n)],ylim=(0,123),yticks=range(0,101,20),
          ylabel='Window error (%)',xlabel='Seconds since switch (windows)')
    b.grid(axis='y');b.legend(ncol=2,loc='upper right',fontsize=9);b.set_title('B   Elapsed time since last observed switch')
    finish(fig,'02_transitions')
def confusion():
    z=table('confusion_by_run').query("stage=='test'")
    cm=LinearSegmentedColormap.from_list('cm',['#F0F5F7','#71BDAF','#00586B']);cm.set_bad('#DAE2E6')
    fig,axes=panel(11.5,4.15)
    names=['Walk','Shuffle','Up','Down','Stand','Sit','Lie']
    for a,n,t in zip(axes,['RF','Transformer'],['A   Random forest','B   Transformer (three-seed mean)']):
        part=z[z.method==n].groupby(['truth','prediction']).mean(numeric_only=True).reset_index()
        mat=part.pivot(index='truth',columns='prediction',values='fraction').loc[LABELS,LABELS].values
        sup=part.groupby('truth')['count'].sum().loc[LABELS]
        a.imshow(mat,vmin=0,vmax=1,cmap=cm,aspect='auto')
        for j in range(7):
            if not sup.iloc[j]:
                a.text(3,j,'Unmeasured (no true endpoints)',va='center',ha='center',color=muted)
                continue
            for k in range(7):
                v=mat[j,k]
                s='0' if v==0 else ('<0.1' if v<.001 else f'{v*100:.1f}')
                a.text(k,j,s,color='white' if v>.68 else (navy if v>0 else '#889DA8'),
                       ha='center',va='center',weight='bold' if j==k else 'normal',fontsize=8.7)
        a.set_xticks(range(7),names,fontsize=8.8);a.set_yticks(range(7),[f'{k} ({v:,.0f})' for k,v in zip(names,sup)],fontsize=8.8)
        for j in np.arange(.5,6):
            a.axhline(j,c='white',lw=1)
        a.set(xlabel='Predicted activity',ylabel='True activity (windows)')
        a.set_title(t)
    finish(fig,'03_confusion')
def ordering():
    fig,(a,b)=panel(10.35,3.6)
    df=table('permutation').query("stage=='test' and group=='all'").set_index('method').loc[DEEP]
    for j,(s,t,c) in enumerate([('original','Original order',teal),('permuted','First 99 shuffled',amber)]):
        bars=a.bar(np.arange(3)+(j-.5)*.36,df['fixed7_'+s],width=.33,color=c,label=t)
        a.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    a.set(xticks=range(3),xticklabels=[label[n] for n in DEEP],ylim=(0,1.07),ylabel='Fixed-seven macro-F1')
    a.grid(axis='y');a.legend(loc='upper center',ncol=2,fontsize=8.6);a.set_title('A   Held-out ordering stress test')
    h=table('history').query("who=='pooled'")
    for stage,cl,lab in [('validation',muted,'Validation'),('test',teal,'Test')]:
        d=h[h.stage==stage].sort_values('seconds')
        b.plot(np.arange(5),d.fixed7,'o-',label=f'{lab} ({d.n.iloc[0]:,})',color=cl,lw=2)
    b.set(xticks=range(5),xticklabels=['0.5','1','2','4','8'],xlabel='Trailing history (seconds)',ylabel='Fixed-seven macro-F1')
    y0,y1=h.fixed7.min(),h.fixed7.max();b.set_ylim(max(0,y0-.045),min(1,y1+.095))
    b.set_title('B   RF at matched decision times');b.legend(loc='upper center',ncol=2,fontsize=8.7);b.grid(axis='y')
    finish(fig,'04_order_history')
def development():
    f=table('cnn_transfer_paired')
    rf=pd.read_csv('checkpoint/results/transfer/paired.csv')
    ans=[rf.accuracy_gain.to_numpy()*100]
    for i in [0,1]:
        ans.append(100*f[f.normalized==i].groupby('subject').accuracy_gain.mean().to_numpy())
    fig,(a,b)=panel(10.2,3.55)
    for i,(v,c,t) in enumerate(zip(ans,[blue,amber,teal],['RF','Raw CNN','Scaled CNN'])):
        a.barh(np.arange(4)+(i-1)*.23,list(v)+[v.mean()],height=.205,color=c,label=t)
    a.axvline(0,c=navy,lw=.7);a.axhline(2.5,c=grid)
    a.set(yticks=range(4),yticklabels=['510','511','512','Mean'],xlabel='Own minus other accuracy (pp)',ylim=(3.47,-1.23))
    a.grid(axis='x');a.legend(loc='upper center',ncol=3,fontsize=8.5,handlelength=1.3,columnspacing=1.0);a.set_title('A   Early labeled history • development only')
    q=table('selection_grid')
    choice=__import__('json').load(open(R/'selected.json'))['epochs']
    for name in DEEP:
        d=q[q.method==name].sort_values('epoch')
        b.plot(d.epoch,d.fixed7,marker='o',c=col[name],lw=2,label=label[name])
        b.scatter(choice[name],d[d.epoch==choice[name]].fixed7.iloc[0],marker='D',s=66,c=col[name],edgecolors='white',zorder=4)
    b.set(xticks=[5,10,15,20],xlabel='Training epoch',ylabel='Mean fixed-seven macro-F1',ylim=(q.fixed7.min()-.02,q.fixed7.max()+.043))
    b.grid(axis='y');b.legend(loc='upper center',ncol=3,fontsize=8.3,handlelength=1.15,columnspacing=1.05);b.set_title('B   Selection on two forward splits')
    finish(fig,'05_development')
def learning():
    q=table('training_by_epoch')
    fig,ax=panel(10.2,3.5)
    for j,stage in enumerate(['forward1','forward2']):
        for n in DEEP:
            s=q[(q.method==n)&(q.stage==stage)].groupby('epoch').weighted_loss.agg(['mean','min','max'])
            ax[j].plot(s.index,s['mean'],color=col[n],label=label[n],lw=1.8)
            ax[j].fill_between(s.index,s['min'],s['max'],color=col[n],alpha=.13)
        ax[j].grid(axis='y');ax[j].set(xlabel='Training epoch',xticks=[1,5,10,15,20],ylabel='Weighted training cross-entropy')
        ax[j].set_title(['A   Train on 501–506','B   Train on 501–509'][j]);ax[j].legend(loc='upper right')
    finish(fig,'06_learning')
def alignment():
    import zipfile,sys
    # Illustration from the original checkpoint only. The plot is saved, not a copy of the raw file.
    with zipfile.ZipFile(sys.argv[1]) as z:
        with z.open('har70plus/513.csv') as f:d=pd.read_csv(f,nrows=100)
    t=pd.to_datetime(d.timestamp)
    x=(t-t.iloc[-1]).dt.total_seconds().to_numpy()
    assert (d.label.iloc[:63]==6).all() and (d.label.iloc[63:]==3).all()
    fig,ax=plt.subplots(figsize=(9.5,2.65),layout='constrained')
    ax.axvspan(x[0],x[63],color='#ecf1f5');ax.axvspan(x[63],x[-1],color='#e0f3ed')
    for k,cl,name in [('back_z',blue,'Back z'),('thigh_z',teal,'Thigh z')]:ax.plot(x,d[k],lw=1.5,color=cl,label=name)
    ax.axvline(x[63],ls='--',color=muted);ax.axvline(0,c=amber,lw=2)
    ax.text((x[0]+x[63])/2,.93,'Standing  •  63 samples',ha='center',va='top',transform=ax.get_xaxis_transform(),weight='bold')
    ax.text(x[63]/2,.93,'Shuffling  •  37 samples',ha='center',va='top',transform=ax.get_xaxis_transform(),weight='bold')
    lo=d[['back_z','thigh_z']].min().min();hi=d[['back_z','thigh_z']].max().max()
    ax.set(xlim=(-2,.01),ylim=(lo-(hi-lo)*.25,hi+(hi-lo)*.3),xlabel='Seconds relative to the decision at t = 0',ylabel='Acceleration (g)')
    ax.legend(ncol=2,loc='lower left');ax.grid(axis='y')
    finish(fig,'07_alignment')
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:alignment()
    if (R/'leaderboard.csv').exists():
        for fn in [mainfig,transitions,confusion,ordering,development,learning]:fn()
