"""Draw the manuscript panels from the finished experiment. No models are refit."""
import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.ticker as mt

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--results',type=Path,default=Path('../ESE4380/results'))
ap.add_argument('--archive',type=Path,default=Path('../ESE4380/data/har70.zip'))
args=ap.parse_args()
out=Path(__file__).resolve().parent/'figures'
out.mkdir(exist_ok=True)
def read(k):return pd.read_csv(args.results/(k+'.csv'))
ink='#1d2935'; navy='#305f8a'; blue='#1c598a'; teal='#006e68'; gray='#5c6976'; light='#d9e0e4'; rust='#ac4921'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'axes.titlesize':9,'axes.labelsize':8.4,'text.color':ink,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#aab8c0',
    'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'ytick.major.size':0,'xtick.major.size':0,
    'grid.color':light,'axes.axisbelow':True,'grid.linewidth':.54,'legend.frameon':False,
    'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left'})
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,facecolor='white')
    plt.close(fig)

def alignment():
    with zipfile.ZipFile(args.archive) as arc:
        with arc.open('har70plus/513.csv') as src:d=pd.read_csv(src,nrows=100)
    assert np.array_equal(d.label,[6]*63+[3]*37)
    t=pd.to_datetime(d.timestamp)
    x=(t-t.iloc[-1]).dt.total_seconds()
    pred=read('validation_predictions').iloc[0]
    assert pred.RF==6 and pred.RF_recent==3 and (pred[[f'Transformer_{k}' for k in (17,42,73)]]==[3,3,1]).all()
    fig,a=plt.subplots(figsize=(5.15,1.35))
    fig.subplots_adjust(left=.05,right=.99,bottom=.12,top=.99)
    a.set_xlim(-2.01,.007)
    a.set_ylim(-.755,.282)
    a.axvspan(x.iloc[0],x.iloc[63],color='#f0f4f7',lw=0)
    a.axvspan(x.iloc[63],0,color='#e0f2ee',lw=0)
    for label,key,c,style in [('Back','back_z',navy,'--'),('Thigh','thigh_z',teal,'-')]:
        a.plot(x,d[key],color=c,ls=style,lw=1.25,label=label)
    a.axvline(x.iloc[63],lw=1,ls=':',color=ink)
    a.axvline(0,lw=1.25,color=ink)
    a.text(-1.35,.175,'Standing  (63 samples)',ha='center',weight='bold',color=navy)
    a.text(-.36,.175,'Shuffling  (37)',ha='center',weight='bold',color=teal)
    a.set(xticks=[-2,-1.5,-1,-.5,0],yticks=[-.6,-.4,-.2,0],xlabel='Time relative to the decision (s)',ylabel='Acceleration (g)')
    a.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.01,0),borderaxespad=.4,handlelength=2,handletextpad=.5,columnspacing=1.2)
    save(fig,'window')

def effects():
    scores=read('mean_scores').query("stage=='test' and input=='original' and group=='all'").set_index(['method','who'])
    paired=read('paired_by_run').query("stage=='test' and method=='Transformer'")
    fig=plt.figure(figsize=(5.48,1.52))
    ax=fig.add_axes([0,.235,.53,.72]);b=fig.add_axes([.565,.235,.425,.72])
    ax.axis('off')
    for a in [ax,b]:
        a.set_ylim(3.42,-1.12)
        a.axhline(2.48,c='#a5b4bf',lw=.7)
        a.axhline(-.5,c='#a5b4bf',lw=.7)
        a.axhline(3.4,c='#a5b4bf',lw=.7)
    ax.set_xlim(0,1)
    for x,s in zip([.005,.323,.518,.729,.99],['ID','n','RF','Transf.','Change']):
        ax.text(x,-.84,s,ha='left' if x<.01 else 'right',va='center',weight='bold',fontsize=8.1)
    for j,who in enumerate(['516','517','518','pooled']):
        rf=scores.loc['RF',who];tr=scores.loc['Transformer',who]
        delta=paired[paired.who==who].sort_values('seed').delta_fixed7.to_numpy()
        assert np.isclose(delta.mean(),tr.fixed7-rf.fixed7)
        for idx,(x,s) in enumerate(zip([.005,.323,.518,.729,.99],
             [who.capitalize(),f'{tr.n:,.0f}',f'{rf.fixed7:.4f}',f'{tr.fixed7:.4f}',f'{delta.mean():+.4f}'.replace('-','−')])):
            ax.text(x,j,s,ha='left' if x<.01 else 'right',va='center',fontsize=8.15,
                    color=(teal if delta.mean()>0 else rust) if idx==4 else ink,weight='bold' if j==3 else 'normal')
        b.hlines(j,delta.min(),delta.max(),lw=1.1,color=gray)
        b.scatter(delta,j+np.array([-.11,0,.11]),s=15,c=navy,zorder=2)
        b.scatter(delta.mean(),j,marker='D',s=29,fc=teal if delta.mean()>0 else rust,ec='white',lw=.6,zorder=3)
    b.axvline(0,0,.86,linestyle='--',lw=.8,color=ink)
    b.set(yticks=[],xticks=[-.1,0,.1,.2],xlim=(-.13,.28),xlabel='Transformer minus RF')
    b.spines['bottom'].set_visible(False)
    b.text(.5,.94,'Change in seven-class F1',transform=b.transAxes,ha='center',va='center',weight='bold',fontsize=8.1)
    ax.text(.0,-.265,'Each dot is one seed. Diamonds show means.',fontsize=7.9,transform=ax.transAxes)
    save(fig,'people')

def timing():
    d=read('mean_scores').query("stage=='test' and input=='original'")
    fig,(a,b)=plt.subplots(1,2,figsize=(5.66,1.96),gridspec_kw={'width_ratios':[.79,1.21]})
    fig.subplots_adjust(wspace=.23,left=.07,right=.99,top=.82,bottom=.13)
    for ax in [a,b]:
        ax.set(ylim=(0,90),yticks=[0,20,40,60,80])
        ax.grid(axis='y')
    a.set_ylabel('Error (%)')
    b.tick_params(axis='y',labelleft=False)
    a.set_title('A   Mixed windows',pad=7,fontsize=8.6)
    b.set_title('B   Time since last change',pad=7,fontsize=8.6)
    bands=['0-0.5','0.5-1','1-2','2-4','4-8','8+']
    ids=['516','517','518']
    for j,(model,m,c,txt,ls) in enumerate([('RF','o',navy,'RF','-'),('RF_recent','s',rust,'RF + recent','--'),('Transformer','D',teal,'Transformer','-')]):
        u=d[(d.method==model)&(d.group=='mixed')].set_index('who').loc[ids]
        a.bar(np.arange(3)+(j-1)*.242,100*u.error,width=.215,color=c)
        g=d[(d.method==model)&(d.who=='pooled')].set_index('group').loc[['after_'+z for z in bands]]
        b.plot(np.arange(6),g.error*100,marker=m,ms=3.8,ls=ls,color=c,lw=1.35,label=txt)
    a.set(xticks=np.arange(3),xticklabels=[f'{w}\n({n:,})' for w,n in zip(ids,u.n)],xlabel='Person (windows)')
    b.set(xticks=np.arange(6),xticklabels=[f'{w}\n({n:,})' for w,n in zip(['0–0.5','0.5–1','1–2','2–4','4–8','8+'],g.n)],xlabel='Seconds (windows)',xlim=(-.22,5.24))
    for ax in (a,b):ax.tick_params(axis='x',labelsize=7.7)
    fig.legend(*b.get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.53,.965),columnspacing=2,handlelength=2.2,handletextpad=.45)
    save(fig,'switches')

def classplot():
    vals=read('posthoc_class_contributions')
    names=['Walking','Shuffling','Upstairs','Downstairs','Standing','Sitting','Lying']
    fig=plt.figure(figsize=(5.59,2.17))
    a=fig.add_axes([0,.19,.635,.78])
    b=fig.add_axes([.653,.19,.333,.78])
    a.axis('off')
    for ax in [a,b]:
        ax.set_ylim(6.47,-1.18)
        ax.axhline(-.49,lw=.7,c=gray)
        ax.axhline(6.45,lw=.7,c=gray)
        for j in (0,2,4,6):ax.axhspan(j-.42,j+.42,fc='#f1f4f6',lw=0)
    a.set_xlim(0,1)
    xs=[.004,.369,.553,.756,.98]
    for j,s in enumerate(['Activity','n','RF','+ recent','Transf.']):
        a.text(xs[j],-.84,s,weight='bold',ha='left' if j==0 else 'right',va='center')
    for j,v in enumerate(vals.itertuples()):
        for k,s in enumerate([names[j],f'{v.support:,.0f}',f'{v.RF:.4f}',f'{v.RF_recent:.4f}',f'{v.Transformer:.4f}']):
            a.text(xs[k],j,s,ha='left' if k==0 else 'right',va='center',color=ink,
                weight='bold' if k>=2 and float(s)==round(max(v.RF,v.RF_recent,v.Transformer),4) else 'normal')
    b.set(yticks=[],xlim=(-.018,.037),xticks=[-.01,0,.01,.02,.03])
    b.tick_params(axis='x',labelsize=7.65,pad=3)
    b.spines['bottom'].set_visible(False);b.axvline(0,ymax=.91,color=ink,lw=.7)
    v=vals.contribution_to_primary_delta.to_numpy()
    b.barh(np.arange(7),v,height=.48,color=[teal if t>0 else rust for t in v])
    b.text(.5,.955,'Contribution to Δ',ha='center',va='center',weight='bold',transform=b.transAxes)
    a.text(0,-.115,'Best F1 in each row is bold.',va='center',fontsize=8,transform=a.transAxes)
    save(fig,'activities')
if __name__=='__main__':
    alignment();effects();timing();classplot()
