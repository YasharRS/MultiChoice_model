"""Independent scalar replay of the completed class-mix link diagnostic."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np

from tools.screen_nmda_charge_choices import own_rows, bound
from tools.seal_nmda_charge_image_review import meta, write_new, read

ROOT=Path(__file__).resolve().parents[1]


def divergence(a,b):
    answer=0.
    for x,y in zip(a,b):
        mid=(x+y)/2
        if x:answer+=.5*x*math.log2(x/mid)
        if y:answer+=.5*y*math.log2(y/mid)
    return answer


def review(producer, output):
    cpu,tick=time.process_time(),time.monotonic()
    report=read(producer);reg=bound(report['registration'])
    for name,digest in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=digest:raise ValueError('Registered diagnostic source changed')
    choices=bound(reg['producer_choice']);proof=bound(reg['independent_choice'])
    if proof['status']!='verified' or choices['held_human_outcomes_read']:
        raise ValueError('Original ownTRAIN independent choice review required')
    policy=bound(reg['choice_registration']);protocol=bound(policy['protocol'])
    ds=protocol['dataset']
    if meta(ds['trials_path'])['sha256']!=ds['trials_sha256']:raise ValueError('Original human data changed')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    human_rows=own_rows(ds['trials_path'],'4class',fold)
    source=report['source_evidence'];bound_source=Path(source['path'])
    if meta(bound_source)!=source:raise ValueError('Evidence bytes differ')
    ids=choices['image_indices']
    with np.load(bound_source,allow_pickle=False) as z:
        original=z['evidence'][ids].copy();labels=z['labels'][ids].copy()
        noise=z['noise'][ids].copy();sources=z['source_ids'][ids].copy()
    if meta(report['matrix']['path'])!=report['matrix']:raise ValueError('Matrix bytes differ')
    matrix=np.load(report['matrix']['path'],allow_pickle=False)
    if meta(report['arrays']['path'])!=report['arrays']:raise ValueError('Diagnostic payload changed')
    with np.load(report['arrays']['path'],allow_pickle=False) as z:
        if not np.array_equal(original,z['raw']) or not np.array_equal(original@matrix,z['mixed']):
            raise ValueError('Raw or mixed evidence differs')
    lookup={(str(s),float(n)):i for i,(s,n) in enumerate(zip(sources,noise))}
    humans=np.zeros((200,6));seen=set()
    for row in human_rows:
        key=(row['source_id'],row['noise_level'])
        if key not in lookup:continue
        i=lookup[key];identity=(i,row['subject_id'])
        if identity in seen or not row['valid_choice']:raise ValueError('Duplicate/invalid human response cannot be filled')
        seen.add(identity);humans[i,row['choice_vision']]+=.05
    if len(seen)!=4000:raise ValueError('All4000actual pilot observations required')
    recomputed={};id_to_i={index:i for i,index in enumerate(ids)}
    all_groups=[np.flatnonzero((labels==c)&(noise==n)) for n in sorted(set(noise)) for c in range(4)]
    scale=read(report['source_manifest']['path'])['fixed_scale95']
    for name in ('reference','candidate'):
        ee=original if name=='reference' else original@matrix
        if np.any(ee.sum(axis=(1,2))==0):raise ValueError('A silent image cannot be assigned invented diagnostic probabilities')
        soft=np.zeros((200,6))
        for i in range(200):
            totals=[sum(float(ee[i,b,k]) for b in range(30)) for k in range(4)]
            total=sum(totals)
            if total:
                for k in range(4):soft[i,k]=totals[k]/total
        specs=[choices['reference_endpoint']] if name=='reference' else choices['candidate_endpoints']
        rows=[]
        for spec in specs:
            if meta(spec['path'])!=spec:raise ValueError('Endpoint bytes changed')
            with Path(spec['path']).open() as f:
                for line in f:
                    r=json.loads(line)
                    if r.get('phase')!='class_mix_paired_source0_TRAIN_R3' and name=='candidate':continue
                    if r.get('phase')!='current_noisy_R10' and name=='reference':
                        # Cached reference uses the registered original phase; select
                        # only canonical data paths, never controls or clean images.
                        if r.get('split')!='test_noisy' or 'control' in r:continue
                    if r.get('index') in id_to_i and r.get('repeat') in (0,1,2):rows.append(r)
        if len(rows)!=600 or len({(r['index'],r['repeat']) for r in rows})!=600:
            raise ValueError('Exactly600actual R3 paths per arm required')
        empirical=np.zeros((200,6));prefix_agree=[];full_agree=[];winner_agree=[]
        latencies=[];fractions=[];bins_used=[];input_errors=[]
        for r in rows:
            i=id_to_i[r['index']]
            if (r['source_id'],r['label'],r['noise_level'])!=(str(sources[i]),int(labels[i]),float(noise[i])):
                raise ValueError('Physical source/class/noise alignment differs')
            col=r['choice'] if r['choice']>=0 else 4 if r['tie'] else 5
            empirical[i,col]+=1/3
            input_errors.append(max(abs(sum(float(ee[i,b,k]) for b in range(30))/30*320/scale-r['input_mean_hz'][k]) for k in range(4)))
            if r['choice']<0:continue
            stop=min(round((50+r['L_s']*1000)/.1)+1,10500)
            widths=[max(0,min(stop,round((50+(b+1)*1000/30)/.1))-round((50+b*1000/30)/.1)) for b in range(30)]
            totals=[sum(float(ee[i,b,k]) for b in range(30)) for k in range(4)]
            prefix=[sum(widths[b]*float(ee[i,b,k]) for b in range(30)) for k in range(4)]
            full=int(np.argmax(totals));before=int(np.argmax(prefix))
            full_agree.append(full==r['choice']);prefix_agree.append(before==r['choice']);winner_agree.append(full==before)
            latencies.append(r['L_s']);fractions.append(sum(widths)/10000);bins_used.append(sum(w>0 for w in widths))
        def mean_js(a,b):
            return sum(divergence(a[g].mean(0),b[g].mean(0)) for g in all_groups)/20
        pear=labels==3
        got=dict(evidence_vs_human_cell_JSD=mean_js(soft,humans),native_vs_human_cell_JSD=mean_js(empirical,humans),
            evidence_vs_native_cell_JSD=mean_js(soft,empirical),
            native_choice_agrees_full_evidence_winner=sum(full_agree)/len(full_agree),
            native_choice_agrees_decision_prefix_winner=sum(prefix_agree)/len(prefix_agree),
            decision_prefix_winner_agrees_full_winner=sum(winner_agree)/len(winner_agree),
            unique_decisions=len(latencies),decisions_before_input_end=sum(t<1 for t in latencies),
            median_native_latency_s=float(np.median(latencies)),median_consumed_input_fraction=float(np.median(fractions)),
            median_exposed_bin_count=float(np.median(bins_used)),
            pear_to_cup=dict(human=float(humans[pear,2].mean()),time_integrated_evidence_fraction=float(soft[pear,2].mean()),actual_native_fraction=float(empirical[pear,2].mean())),
            maximum_native_input_mean_hz_error=max(input_errors),unique_decision_mask_not_used_to_fill_omissions=True)
        def compare(a,b):
            if isinstance(a,dict):
                if set(a)!=set(b):raise ValueError('Diagnostic fields differ')
                for k in a:compare(a[k],b[k])
            elif not math.isclose(a,b,rel_tol=0,abs_tol=1e-12):raise ValueError('Independent scalar diagnostic differs')
        compare(got,report['results'][name]);recomputed[name]=got
    result=dict(schema='independent_class_mix_native_link_TRAIN_review_v29',status='verified',
        producer=meta(producer),registration=report['registration'],results=recomputed,
        conclusions=dict(time_integrated_fractions_not_native_response_probabilities=True,
            early_commitment_measured_not_assumed=True, causality_or_input_truncation_bug_proven=False,
            R3_is_not_precise_per_image_probability=True,
            requires_native_objective_for_any_new_connector_or_Wang_tuning=True),
        models_fitted=0,new_native_paths=0,held_human_outcomes_read=False,best_replaced=False,
        human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_new(output,result)
    print(json.dumps(dict(status=result['status'],results=recomputed)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();review(a.producer,a.output)
