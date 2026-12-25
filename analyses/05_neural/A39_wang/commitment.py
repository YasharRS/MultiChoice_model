"""Rebuild the four predecision examples from published spike counts, with no extra trajectories."""
from pathlib import Path
import sys, argparse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archives', type=Path, required=True, help="Archive directory containing 3class/raw and 4class/raw")
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
out = args.out
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from A39_wang import reader as rd
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,'axes.linewidth':.6,
 'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'svg.fonttype':'none',
 'text.color':'#182f40','axes.labelcolor':'#182f40','axes.spines.top':False,
 'axes.spines.right':False,'xtick.major.size':2.6,'ytick.major.size':2.6,
 'xtick.color':'#284455','ytick.color':'#284455','axes.edgecolor':'#405968'})
fig,axs=plt.subplots(2,2,figsize=(173.8/25.4,126/25.4))
fig.subplots_adjust(top=.85,bottom=.103,left=.105,right=.976,hspace=.81,wspace=.33)
colors={'cow':'#144c8b','dog':'#ca7223','horse':'#008075','car':'#198398','cup':'#9f4f84','pear':'#bb5727'}
styles={'cow':'-','dog':'--','horse':'-.','car':'-','cup':':','pear':'-.'}
data=[]
for row,task in enumerate(('3class','4class')):
    cfg=rd.read_rule(task)
    window=int(cfg['window_ms']*10)
    with np.load(rd.RELEASE/'reference/aggregate_reference.npz') as r:
        src,y,lvl,classes=(r[task+'__'+k] for k in ('source_id','labels','noise','classes'))
    with np.load(rd.RELEASE/task/'expected.npz') as a:
        im=a['image_indices_0']; c=a['choice']; rep=a['repeat' if row==0 else 'repeat_ids']
        for col,level in enumerate([68,92]):
            eligible=(rep==0)&(lvl[im]==level)&(c>=0)&((c==y[im])==(col==0))&np.isfinite(a['confidence_fixed50'])
            j=min(np.flatnonzero(eligible),key=lambda z:src[im[z]])
            t=float(a['crossing_time_ms'][j]); tick=round(t*10)
            for path in sorted((args.archives/task/'raw').glob('r00_*.npz')):
                rd.replay.check_file(path,rd.replay.read(rd.RELEASE/'artifact_sha256.json')[task+'/raw/'+path.name])
                with np.load(path) as z:
                    match=np.where((z['phase']=='data')&(z['image_indices_0']==im[j]))[0]
                    if len(match):
                        counts=z['pool_counts'][match[0]]
                        break
            else: raise RuntimeError('No exact match')
            opt,tx,_=rd.audit(counts[None],cfg)
            assert tx[0]==tick and opt[0]==c[j]
            s=np.cumsum(counts[:,:tick+1],axis=-1,dtype=np.int64)
            s[:,window:]-=s[:,:-window].copy()
            rates=s/(cfg['pool_size']*cfg['window_ms']/1000)
            cc=counts[:,tick-499:tick+1].sum(1)/(cfg['pool_size']*.05)
            gap=cc[c[j]]-np.delete(cc,c[j]).max()
            mapping=rd.replay.read(rd.RELEASE/task/'protocol.json')['confidence_mapping'] if row else {'slope':1.0000024588542076,'intercept':-0.48971054142171266}
            np.testing.assert_allclose(100/(1+np.exp(-mapping['intercept']-mapping['slope']*np.log1p(gap))), a['confidence_fixed50'][j],atol=1e-9,rtol=0)
            conf=float(a['confidence_fixed50'][j]); panel='ABCD'[2*row+col]
            ax=axs[row,col]
            x=np.arange(tick+1)/10
            for i,label in enumerate(classes):
                ax.plot(x,rates[i],color=colors[label],lw=1,ls=styles[label],label=label.capitalize(),zorder=3+i)
            ax.axvspan(t-50,t,facecolor='#dfeef4',zorder=-2)
            ax.axhline(cfg['threshold_hz'],color='#5c7482',lw=.7,ls=(0,(5,3)))
            ax.axvline(t,color='#233d50',lw=.7,ls=':')
            ax.set_xlim(0,t*1.046)
            ax.set_ylim(-.04*rates.max(),max(cfg['threshold_hz'],rates.max())*1.15)
            ax.text(-.169,1.115,panel,weight='bold',fontsize=10.5,transform=ax.transAxes)
            ax.text(.0,1.119,f'{classes[y[im[j]]].capitalize()}  →  {classes[c[j]].capitalize()}    ({level}% replaced)',fontsize=9,weight='bold',transform=ax.transAxes)
            ax.text(.035,.77 if panel=='D' else .92,f'Choice at {t:.1f} ms\nConfidence {conf:.1f}',va='top',fontsize=8,linespacing=1.36,transform=ax.transAxes)
            ax.set_ylabel('Firing rate (Hz)')
            if row: ax.set_xlabel('Circuit time (ms)',labelpad=2)
            ax.set_xticks(np.arange(0,t+1,25 if t<160 else (50 if t<300 else 100)))
            print(task,panel,'image',im[j],level,'choice',classes[c[j]],'t',t,'rate',rates[:,tick],'50ms gap',gap,'confidence',conf)
            data.append([panel,task,im[j],classes[y[im[j]]],classes[c[j]],level,t,gap,conf])
    axh,axl=axs[row,0].get_legend_handles_labels()
    top=.966-.482*row
    fig.text(.035,top,f'{row+3} choices   /   {cfg["window_ms"]:g} ms window',weight='bold',fontsize=8.6,va='center')
    fig.legend(axh,axl,ncol=len(classes),frameon=False,handlelength=2.1,loc='center right',bbox_to_anchor=(.98,top),columnspacing=1.5,fontsize=8)
pd.DataFrame(data,columns=['panel','task','stimulus_index','true','choice','replacement','commit_ms','confidence_gap_hz','confidence']).to_csv(out/'commitment_examples.csv',index=False)
for ext in ['pdf','svg']:fig.savefig(out/f'commitment.{ext}')
plt.close(fig)
