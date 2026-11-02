"""One registered gate0 versus gate1 TRAIN screen on unchanged actual spikes.

New K4 human-trained heads are distinct from closed old-visual temporal studies.
No new native repetitions, observer fits, held-human scores or SNN updates.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from tools.derive_lower_readout_views import project,source_inventory,load_batch
from tools.screen_collapsing_readout import inner_blocks
from tools.audit_native_link_human_result import choice_metrics,response_matrix
from tools.fit_native_link_observers import check_native,binding
from tools.kaggle_parallel_vision import write_json


def eligibility(train,old,new,fold,controls):
    base=choice_metrics(train,old);value=choice_metrics(train,new)
    def score(m):return .5*(m['choice_jsd']/fold['norms']['choice_jsd']+m['accuracy_mae']/fold['accuracy_margin'])
    changes=[]
    for sources in inner_blocks(train,4):
        h=[r for r in train if r['source_id'] in sources];a=choice_metrics(h,[r for r in old if r['source_id'] in sources]);b=choice_metrics(h,[r for r in new if r['source_id'] in sources])
        changes.append(1-score(b)/score(a) if score(a)>0 else 0.)
    matrix=response_matrix(new,False);recall=[sum(v[label] for (noise,k),v in matrix.items() if k==label)/sum(k==label for noise,k in matrix) for label in range(4)]
    unique=float(sum(v[:4].sum() for v in matrix.values())/len(matrix));accuracy=sum(recall)/4
    technical=accuracy>.25 and min(recall)>0 and unique>=.8
    qualified=bool(controls and technical and all(value[m]<=base[m]+1e-12 for m in base) and sum(g>=.05 for g in changes)>=3)
    return dict(reference=base,candidate=value,inner_source_block_relative_gains=changes,blocks_ge5percent=sum(g>=.05 for g in changes),
        control_eligible=bool(controls),eligible=qualified,choice_score=score(value),class_recall=recall,balanced_accuracy=accuracy,
        unique_decision_fraction=unique,held_human_outcomes_used=False)


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Never repeat or overwrite this scientific screen')
    reg=read(registration)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered gate interpretation changed')
    for name in ('native_bank','protocol','observer_registration','TRAIN_trigger','prior_ledger'):
        if binding(reg[name]['path'])!=reg[name]:raise ValueError('Bound screen input changed: '+name)
    output.mkdir(parents=True);tick=time.monotonic();cpu=time.process_time();protocol=read(reg['protocol']['path'])
    reference,heads=check_native(reg['native_bank']['path'],read(reg['observer_registration']['path']))
    humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class'];inventories={};control_proofs={}
    for runid in reg['native_runs']:
        found,_=source_inventory(runid);inventories.update(found)
    old_policy=reg['old_policy'];new_policy=dict(old_policy,gate_fraction=1.);views={}
    for arm,rows in [('reference',reference),*heads.items()]:
        groups=defaultdict(list)
        for r in rows:groups[(r['physical_native_path']['ref'],r['batch'])].append(r)
        projected=[]
        for (ref,batch),values in groups.items():
            if time.monotonic()-tick>1800:raise TimeoutError('Readout screen save watchdog')
            job,inv=inventories[ref]
            if job['decision_readout']!=old_policy:raise ValueError('Reference/head readout differs')
            if ref not in control_proofs:
                proof={}
                for i in (0,1):
                    meta,raw=load_batch(inv,i,4);r=apply_policy(causal_rates(raw['pool_counts']),raw['time_ms'],new_policy,window_ms=1000.)
                    if i==0:proof['background_crossings']=int((~r['timeout']).sum())
                    else:proof['preferred']=preferred_response(meta['items'],r['choice'],4)
                proof['eligible']=proof['background_crossings']<=1 and proof['preferred']['eligible'];control_proofs[ref]=proof
            meta,raw=load_batch(inv,batch,4)
            projected.extend(project(raw,values,old_policy,new_policy))
        projected.sort(key=lambda r:r['index'])
        if len(projected)!=720 or {r['index'] for r in projected}!=set(range(720)):raise ValueError('Incomplete actual720image view')
        path=output/(arm+'_gate1.jsonl')
        with path.open('x',encoding='utf-8') as f:
            for r in projected:f.write(json.dumps(r,separators=(',',':'))+'\n')
        views[arm]=dict(rows=projected,endpoint=binding(path),control_eligible=all(control_proofs[r['physical_native_path']['ref']]['eligible'] for r in rows))
        write_json(output/'progress.json',dict(phase='replaying_saved_native_spikes',heads_complete=len(views),heads_total=11,elapsed_seconds=time.monotonic()-tick));print(json.dumps(dict(head=arm,complete=len(views),total=11)),flush=True)
    contexts=[]
    for grouping in ('source','subject'):
        field='source_id' if grouping=='source' else 'subject_id'
        for fold in protocol['tasks']['4class']['folds'][grouping]:
            name=grouping+'_'+str(fold['fold']);train=[r for r in humans if r[field] in fold['train_ids']]
            subset=lambda rows:[r for r in rows if r['source_id'] in fold['train_ids']] if grouping=='source' else rows
            refcheck=eligibility(train,subset(reference),subset(views['reference']['rows']),fold,views['reference']['control_eligible'])
            matched_reference=subset(views['reference']['rows']) if refcheck['eligible'] else subset(reference)
            h0=subset(heads[name]);h1=subset(views[name]['rows'])
            checks={}
            for key,values,control in (('gate0',h0,True),('gate1',h1,views[name]['control_eligible'])):
                checks[key]=eligibility(train,matched_reference,values,fold,control)
                if key=='gate1':
                    within_head=eligibility(train,h0,values,fold,control);checks[key]['within_head_gain']=within_head
                    checks[key]['eligible']=checks[key]['eligible'] and within_head['eligible']
            allowed=[(name,point) for name,point in checks.items() if point['eligible']]
            selected=min(allowed,key=lambda p:(p[1]['choice_score'],p[0]))[0] if allowed else 'matched_reference'
            contexts.append(dict(context=name,train_signature=fold['train_signature'],reference_gate=1. if refcheck['eligible'] else 0.,
                reference_late_gate_check=refcheck,head_views=checks,selected=selected,held_human_outcomes_used=False))
    result=dict(schema='new_K4_human_head_late_gate_TRAIN_screen_v1',status='complete',registration=binding(registration),
        contexts=contexts,controls=control_proofs,view_files={n:dict(endpoint=v['endpoint'],control_eligible=v['control_eligible']) for n,v in views.items()},
        source_late_head_qualifications=sum(c['context'].startswith('source_') and c['selected']=='gate1' for c in contexts),
        subject_late_head_qualifications=sum(c['context'].startswith('subject_') and c['selected']=='gate1' for c in contexts),
        source_reference_gate_qualifications=sum(c['context'].startswith('source_') and c['reference_gate']==1. for c in contexts),
        new_process_seconds={'3class':0.,'4class':time.process_time()-cpu},wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],
        all_prior_costs_retained=True,new_native_paths=0,derived_views_are_not_independent_repetitions=True,
        new_observer_fits=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'result.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.registration,a.output)
    print(json.dumps({k:r[k] for k in ('status','source_late_head_qualifications','subject_late_head_qualifications','source_reference_gate_qualifications','new_native_paths')}))
