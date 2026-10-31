"""Internal human-choice ranking of real native readout views, not a full fit."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import balanced_weights,choice_matrix
from behavioral.research.study import folds
from behavioral.research.control_eligibility import preferred_response


def fold_choice_scores(human,native,choices,ties,k,mapping):
    choices=np.asarray(choices);ties=np.asarray(ties);records=[]
    if choices.ndim!=2 or choices.shape!=ties.shape or choices.shape[1]!=len(native):raise ValueError('Native view/column alignment differs')
    if choices.dtype.kind not in 'iu' or np.any(choices< -1) or np.any(choices>=k) or np.any((choices>=0)&ties):
        raise ValueError('Choice codes must be actual population indices or unanswered')
    for kind,groups in mapping.items():
        field='source_id' if kind=='source' else 'subject_id'
        for number in range(5):
            held=[r for r in human if groups[r[field]]==number]
            conditions,p=choice_matrix(held,k,True,balanced_weights(held,True));lookup={v:i for i,v in enumerate(conditions)}
            ids=np.array([i for i,r in enumerate(native) if kind=='subject' or groups[r['source_id']]==number],int)
            rows=[native[i] for i in ids];weights=balanced_weights(rows,False)
            index=np.array([lookup[float(r['noise_level']),r['label']] for r in rows])
            if set(index)!=set(range(len(conditions))):raise ValueError('Human/native condition coverage differs')
            scores=[]
            for c,t in zip(choices[:,ids],ties[:,ids]):
                category=np.where(c>=0,c,np.where(t,k,k+1)).astype(int)
                if np.any(category>=k+2):raise ValueError('Response category outside the real model')
                q=np.zeros_like(p);np.add.at(q,(index,category),weights);q/=q.sum(axis=1,keepdims=True)
                mid=(p+q)/2;scores.append(float(np.mean(np.sum(.5*(rel_entr(p,mid)+rel_entr(q,mid)),axis=1))/np.log(2)))
            records.append(dict(grouping=kind,fold=number,choice_jsd=scores))
    return np.mean([r['choice_jsd'] for r in records],axis=0),records


def score(bank,human_root,benchmark,output):
    bank,human_root,benchmark,output=map(Path,(bank,human_root,benchmark,output))
    if output.exists():raise FileExistsError('Preserve each view selection investigation')
    m=read(bank)
    if (m['schema']!='compact_verified_native_readout_grid_v1' or m['status']!='derived' or m['new_neural_trials']!=0
            or m['cohort_sha256']!=sha(human_root/'cohort.json') or sha(m['source_proof'])!=m['source_proof_sha256']
            or sha(m['source_inventory'])!=m['source_inventory_sha256']
            or sha(m['native_rows'])!=m['native_rows_sha256'] or sha(m['outcomes'])!=m['outcomes_sha256']):
        raise ValueError('Unchanged native derivation, source proofs and cohort required')
    rows=read_endpoints(m['native_rows']);k=int(m['task'][0]);ids=np.array([i for i,r in enumerate(rows) if r['noise_level']>0],int)
    data=[rows[i] for i in ids];sources={r['source_id'] for r in data};full=load_rows(human_root,m['task']);human=[r for r in full if r['source_id'] in sources]
    if len(full)!=3600*k or len({r['subject_id'] for r in human})!=20:raise ValueError('All20 human subjects required')
    labels={r['source_id']:r['true_label_vision'] for r in human}
    if any(labels[r['source_id']]!=r['label'] for r in data):raise ValueError('Human/model class alignment differs')
    maps={kind:folds(human,kind) for kind in ('source','subject')};views=[]
    with np.load(m['outcomes'],allow_pickle=False) as a:
        aggregate,records=fold_choice_scores(human,data,a['choice'][:,ids],a['tie'][:,ids],k,maps)
        bg=[i for i,r in enumerate(rows) if r['phase']=='background_control']
        if len(bg)!=20:raise ValueError('Exactly20 unique background controls required, never duplicated shard controls')
        for index,config in enumerate(m['views']):
            blank=int(np.count_nonzero(~a['timeout'][index,bg]));preferred=preferred_response(rows,a['choice'][index],k)
            unique=a['choice'][index,ids]>=0
            views.append(dict(config,view_index=index,controls_eligible=blank<=1 and preferred['eligible'],
                background_crossings=blank,preferred_control=preferred,choice_jsd=float(aggregate[index]),
                unique_decisions=int(unique.sum()),unanswered=int((~unique).sum()),
                fraction_of_unique_at_gate=float(np.mean(a['at_availability_gate'][index,ids][unique])) if unique.any() else None,
                neural_latency_s_quantiles=np.quantile(a['neural_latency_ms'][index,ids][unique]/1000,[.1,.5,.9]).tolist() if unique.any() else None))
    ranking=sorted([v for v in views if v['controls_eligible']],key=lambda v:(v['choice_jsd'],v['view_index']))
    result=dict(schema='internal_native_readout_choice_screen_v1',status='complete',task=m['task'],views=views,ranking=ranking,
        folds=records,fold_mapping=maps,source_bank_sha256=sha(bank),source_bank=str(bank.resolve()),
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),benchmark_sha256=sha(benchmark),
        unchanged_human_choice_bound=read(benchmark)['thresholds_95']['choice_jsd'],
        actual_native_noisy_paths=len(data),covered_human_trials=len(human),full_human_trials=len(full),
        new_neural_trials=0,views_are_not_repetitions=True,scope='Exploratory internal choice-only ranking, not independent validation or complete choice/time/confidence fitting.',
        no_observation_parameters_fitted=True,goal_achieved=False,code_sha256=sha(__file__))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank','human-root','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();v=score(a.bank,a.human_root,a.benchmark,a.output)
    print(json.dumps(dict(task=v['task'],eligible=len(v['ranking']),original=v['views'][0]['choice_jsd'],top=v['ranking'][:3],full_fit=False)))
