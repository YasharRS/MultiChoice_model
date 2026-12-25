"""Where does the rival most often named by people lead in the model?
Reproduce from the project root after generating the A39 and A41 caches.
Only aggregate counts leave memory. The script writes no individual choices.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, sys, importlib
import numpy as np
import pandas as pd

def audit(root, data, cache, out):
    cat = root/'analyses'
    sys.path.insert(0,str(cat))
    trace=importlib.import_module("05_neural.A41_origins.trace")
    checks=[]
    cond=pd.read_csv(cat/'01_behavior/A40_fit/files/choice_shares.csv')
    records=[]
    for task in ['3class','4class']:
        d=trace.load(SimpleNamespace(data_dir=data,visual=cache/'visual',cache=cache/'cache'),task)
        y,c,err = d.y,d.c,d.flags['error']
        k=d.k
        # Use common times and windows, separate from decision-specific windows.
        _, pre, drive = trace.sensory(d.v,d.idx,np.full(len(c),1017))
        assert (d.z.commit_ms[d.hit]>101.7).all()
        def compare(x):
            # Identify the leader among *non-targets* only, counting ties
            # (including no activity) separately, with the A41 tolerance.
            z=x.copy()
            z[np.arange(len(y)),y]=0
            l=trace.lead(z)
            assert not (l==y).any()
            return l
        sig={'early_count':pre,'early_input':drive,'early_rate':d.z.fixed[:,35],
             'count':d.prefix,'input':d.dose,'rate':d.z.event[:,50]}
        leader={n:compare(z) for n,z in sig.items()}
        assert (leader['input'][d.flags['error'] & (d.b==c)]==c[d.flags['error'] & (d.b==c)]).all()
        ref=pd.read_csv(cat/'05_neural/A41_origins/files/origins_summary.csv')
        exp=ref[(ref.task==task)&(ref.category=='all')&(ref.replacement_pct=='all')].iloc[0]
        assert (err & (d.route=='all_match')).sum()==exp.all_match
        assert (err & (d.b==c) & (d.a==y)).sum()==exp.count_target_input_chosen
        if k==4:
            pear=np.where(d.cats=='pear')[0].item()
            cup=np.where(d.cats=='cup')[0].item()
            _,_,_,_,_,human,_,_=trace.images.load(data,task)
            h=human.loc[~human.correct.astype(bool)]
            shared=np.intersect1d(np.unique(d.idx[err]),h.vision_sample_index.unique())
            for level,use in [('68-86',d.z.noise<92),('92',d.z.noise==92)]:
                for group,elig in [('named_errors',err),('all_resolved',d.hit),('shared_errors',err&np.isin(d.idx,shared))]:
                    m=(y==pear)&use&elig
                    q=dict(level=level,group=group,paths=int(m.sum()),images=len(np.unique(d.idx[m])),objects=len(np.unique(d.obj[m])))
                    hi=h.loc[h.vision_sample_index.isin(np.unique(d.idx[m]))]
                    q.update(human_errors_for_images=len(hi),human_cup_for_images=int((hi.choice_vision==cup).sum()),model_cup=int((m&(c==cup)).sum()))
                    for name,z in sig.items():
                        q[name+'_cup_first']=int((m&(leader[name]==cup)).sum())
                        q[name+'_cup_nonzero']=int((m&(z[:,cup]>0)).sum())
                    checks.append(q)
        for meta,mask in trace.groups(d):
            if meta['category']=='all': continue
            catname=meta['category']
            cell=cond[(cond.task==task)&(cond.category==catname)&(cond.replacement_pct==meta['replacement_pct'])&(cond.role=='rival')]
            assert mask.sum()==360 and len(cell)==k-1
            m=mask&err
            assert m.sum()==cell.wang_count.sum()
            assert m.sum()>0
            for row in cell.itertuples():
                j=list(d.cats).index(row.response)
                chosen=m & (c==j)
                assert chosen.sum()==row.wang_count
                rec=dict(**meta,rival=row.response, human_named_errors=cell.human_count.sum(),
                    human_to_rival=row.human_count,human_modal=int(row.human_count==cell.human_count.max()),
                    model_named_errors=m.sum(),model_to_rival=chosen.sum(),model_error_images=len(np.unique(d.idx[m])),
                    error_objects=len(np.unique(d.obj[m])),model_omissions=(mask & ~d.hit).sum())
                for key,l in leader.items():
                    rec[key+'_among_rivals']=int((m&(l==j)).sum())
                    rec[key+'_tie_or_silent']=int((m&(l<0)).sum())
                    rec[key+'_overall']=int((m&(trace.lead(sig[key])==j)).sum())
                rec['all_three_overall_and_chosen']=int((chosen&(d.route=='all_match')).sum())
                rec['target_count_rival_input_chosen']=int((chosen&(d.a==y)&(d.b==j)).sum())
                records.append(rec)
    pd.DataFrame(checks).to_csv(out/'pear_check.csv',index=False,lineterminator='\n')
    df=pd.DataFrame(records)
    by=['task','category','replacement_pct']
    assert len(df)==90 and len(df.groupby(by))==35
    for key in leader:
        g=df.groupby(by)
        assert (g[key+'_among_rivals'].sum()+g[key+'_tie_or_silent'].first()==g.model_named_errors.first()).all()
    df.to_csv(out/'rival_stages.csv',index=False,lineterminator='\n')
    modal=df[df.human_modal>0]
    print('modal rivals per condition:',modal.groupby(by).size().value_counts().to_dict())
    print(modal[['task','category','replacement_pct','rival','human_to_rival','human_named_errors','model_named_errors','model_error_images','model_to_rival','count_among_rivals','input_among_rivals','rate_among_rivals']].to_string(index=False))
    print(modal[modal.category=='pear'].to_string(index=False))
    print('Directional match among leaders of ALL categories',df.groupby('task')[['all_three_overall_and_chosen','target_count_rival_input_chosen']].sum())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    audit(args.root,args.data,args.cache,args.out)
