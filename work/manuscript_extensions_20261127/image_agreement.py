"""Image-level reconstruction and leave-one-person-out human references."""
from common import *
from scipy.stats import rankdata

def rowcorr(x,y,rank=True):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if rank:x,y=rankdata(x,axis=1),rankdata(y,axis=1)
    x=x-x.mean(1,keepdims=True);y=y-y.mean(1,keepdims=True)
    den=np.sqrt((x*x).sum(1)*(y*y).sum(1))
    return np.divide((x*y).sum(1),den,out=np.full(len(x),np.nan),where=den>0)

def center(x,cells):
    x=x.copy()
    for cell in np.unique(cells):x[:,cells==cell]-=x[:,cells==cell].mean(1,keepdims=True)
    return x

def summarize(x,m,cells,rank=True,conditional=False,weights=None):
    weights=np.ones(20) if weights is None else weights
    total=weights.sum()
    loo=((weights[:,None]*x).sum(0)[None,:]-weights[:,None]*x)/(total-weights[:,None])
    mm=np.broadcast_to(m,x.shape)
    if conditional:x,loo,mm=[center(v,cells) for v in [x,loo,mm]]
    return rowcorr(x,mm,rank),rowcorr(x,loo,rank)

def main():
    records={};fig,axs=plt.subplots(2,3,figsize=(173.8/25.4,134/25.4))
    fig.subplots_adjust(left=.095,right=.985,top=.90,bottom=.17,wspace=.49,hspace=.64)
    table=[]
    for ti,task in enumerate(['3class','4class']):
        ref,a,h,meta=load_task(task);n=len(ref['labels']);persons=sorted(h['subject'].unique())
        hc=np.full((20,n,3),np.nan)
        for i,person in enumerate(persons):
            q=h[h['subject']==person];idx=q['image'].to_numpy(int)
            hc[i,idx]=np.column_stack([q['correct'].astype(float),q['D'],q['C']])
        nm=np.column_stack([a['correct'].astype(float),a['D_s'],a['C']])
        model=np.stack([fmean(nm[a['image']==j],axis=0) for j in range(n)])
        out={}
        for e,title in enumerate(['Accuracy','Departure D','Confidence']):
            keep=np.isfinite(hc[:,:,e]).all(0)&np.isfinite(model[:,e]);ids=np.flatnonzero(keep)
            x,m=hc[:,keep,e],model[keep,e]
            cells=ref['labels'][keep]*5+np.searchsorted(LEVELS,ref['noise'][keep])
            objects=meta['source_objects'][keep]
            blocks=[]
            for c in np.unique(ref['labels'][keep]):
                blocks.append([np.flatnonzero((objects==obj)&(ref['labels'][keep]==c))
                               for obj in sorted(set(objects[ref['labels'][keep]==c]))])
            point={};draws=np.full((2000,2,3),np.nan);rng=np.random.default_rng(2026112700+10*ti+e)
            for conditional in [False,True]:
                mr,hr=summarize(x,m,cells,conditional=conditional)
                pr,ph=summarize(x,m,cells,rank=False,conditional=conditional)
                point['condition_centered' if conditional else 'marginal']=dict(
                    model_person_spearman=mr,human_LOPO_spearman=hr,
                    mean_model_person=float(mr.mean()),mean_human_LOPO=float(hr.mean()),
                    mean_difference_model_minus_LOPO=float((mr-hr).mean()),
                    model_person_pearson_sensitivity=pr,human_LOPO_pearson_sensitivity=ph)
            for d in range(2000):
                people=rng.integers(20,size=20);weights=np.bincount(people,minlength=20)
                selected=np.concatenate([np.concatenate([b[j] for j in rng.integers(len(b),size=len(b))]) for b in blocks])
                for j,conditional in enumerate([False,True]):
                    mr,hr=summarize(x[:,selected],m[selected],cells[selected],conditional=conditional,weights=weights)
                    draws[d,j]=[(mr*weights).sum()/20,(hr*weights).sum()/20,((mr-hr)*weights).sum()/20]
            for j,key in enumerate(['marginal','condition_centered']):
                point[key]['CI95_crossed_participant_object']=np.quantile(draws[:,j],[.025,.975],axis=0)
                table.append(dict(task=task,endpoint=title,analysis=key,n_images=len(ids),
                    model_person=point[key]['mean_model_person'],human_LOPO=point[key]['mean_human_LOPO'],
                    model_minus_LOPO=point[key]['mean_difference_model_minus_LOPO'],
                    difference_CI_lower=float(np.quantile(draws[:,j,2],.025)),difference_CI_upper=float(np.quantile(draws[:,j,2],.975))))
            ax=axs[ti,e];offsets=np.linspace(-.08,.08,20)
            for j,key in enumerate(['marginal','condition_centered']):
                q=point[key]
                for who,col,off in [('human_LOPO_spearman',HUMAN,-.14),('model_person_spearman',MODEL,.14)]:
                    vals=q[who];ax.scatter(j+off+offsets,vals,color=col,s=3,alpha=.5,zorder=2)
                    mu=vals.mean();ci=q['CI95_crossed_participant_object'][:,1 if who.startswith('human') else 0]
                    ax.plot([j+off-.07,j+off+.07],[mu,mu],color=col,lw=1.4)
                    ax.vlines(j+off,ci[0],ci[1],color=col,lw=.8)
                    ax.hlines(ci,[j+off-.035]*2,[j+off+.035]*2,color=col,lw=.8)
            ax.axhline(0,color='#bbc4ca',lw=.6)
            ax.set_xticks([0,1],['All images','Within cell']);ax.set_ylabel('Spearman correlation')
            ax.set_title(f'{len(ref["classes"])} categories: {title}',pad=7);panel(ax,ti*3+e,x=-.24)
            ax.text(.5,.04,f'n = {len(ids)} shared images',transform=ax.transAxes,ha='center',fontsize=7)
            out[title]=dict(n_images=len(ids),image_indices_0=ids,n_human=20,native_repeats=10,
                source_objects=len(set(objects)),estimates=point)
            print(task,title,len(ids),{key:[round(point[key]['mean_model_person'],3),round(point[key]['mean_human_LOPO'],3)] for key in point},flush=True)
        records[task]=out
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([],[],color=HUMAN,label='Human reference (other 19 people)'),Line2D([],[],color=MODEL,label='Model (R10 mean)')],
        loc='upper center',ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(.54,.995))
    fig.text(.095,.075,'Dots: people. Bars: conditional 95% crossed participant/object bootstrap intervals.',fontsize=7)
    fig.text(.095,.044,'Within cell: category x replacement means removed before ranking. Same fitted cohort.',fontsize=7)
    figure=savefig(fig,'image_agreement_LOPO',134)
    pd.DataFrame(table).to_csv(OUT/'data/image_agreement_summary.csv',index=False)
    dump(OUT/'data/image_agreement_results.json',dict(date='2026-11-27',tasks=records,figures=[figure],source_files=PINS,
        protocol='20 human image observations; each target person excluded from human group. Fixed all20-person-complete image support per endpoint. Model endpoints average all eligible R10 paths, accuracy counts unresolved as incorrect.',
        intervals='2000 crossed participant/source-object draws within category; leave all copies of target identity out of resampled reference; preserve noise variants as blocks. Fixed model image means/masks/model selection; intervals omit native and selection uncertainty.',
        rank_method='Spearman primary; Pearson sensitivity stored; all bootstrap draws are resampling, not additional people/repeats.',
        same_fitted_cohort=True,independent_validation=False,new_neural_runs=0))

if __name__=='__main__':main()
