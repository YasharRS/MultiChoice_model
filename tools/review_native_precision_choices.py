"""Prospective ownTRAIN review of the exact cached-R1 plus two native streams.

Never fits, reads held human targets, imputes responses or promotes a pilot to
full source validation/final R10. Outcome frequencies are scoring summaries.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_precision_choice import paired_R3,score_R3,R3_gate
from behavioral.research.drive_time_native_choice import require,subset_counts,noimage_choices,score,original_gate,coverage
from tools.review_drive_time_native_choices import binding,bound,load_plan
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def load(registration):
    reg=read(registration)
    require(reg['schema']=='prospective_fixed_parameter_source_TRAIN_R3_choice_review_v1','Explicit prospective R3 policy required')
    for name,digest in reg['source_sha256'].items():require(sha(ROOT/name)==digest,'Registered reviewer changed: '+name)
    design=bound(reg['design']);jobs=bound(reg['native_jobs']);pre=bound(reg['independent_input_preflight'])
    require(pre['status']=='verified_not_submitted' and pre['jobs_manifest']==reg['native_jobs'],'Immutable assembled preflight differs')
    prior,_,oldplanned,tasks,_=load_plan(reg['original_choice_policy']['path'])
    require(binding(reg['original_choice_policy']['path'])==reg['original_choice_policy'] and prior['protocol']==reg['protocol']
        and prior['inputs']==reg['inputs'] and prior['reference_bank']==design['reference_bank'],'Original protocol/TRAIN/reference differs')
    oldbanks={'original':bound(design['original_gain_bank']),'mean_matched':bound(design['matched_gain_bank'])}
    oldentries={rule:{(c['task'],c['context']):c for c in bank['candidates']} for rule,bank in oldbanks.items()}
    require(all(b['status']=='verified' for b in oldbanks.values()),'Verified actual cached R1 required')
    planned={};cover=[]
    for job in jobs['jobs']:
        task=job['tasks'][0];p=job['native_plan'];r=p['reference_repeat'];rule=p['gain_rule']
        require(job['current_native_precision_R3'] and job['human_bridge_registration']==reg['design']
            and r in (1,2) and job['native_seed']==2026110201,'Registered exact extension differs')
        for candidate in p['candidates']:
            name=candidate['evidence_case'];context,family=name.split('__');key=task,rule,name
            require(context in ['source_'+str(i) for i in range(5)],'Only all five source-TRAIN contexts')
            old=oldentries[rule][task,name];ids=p['coverage']['image_indices_by_context'][name]
            require(ids==old['image_indices']==oldplanned[task,name]['indices'] and sha(old['endpoint_path'])==old['endpoint_sha256'],
                'Original preselected TRAIN images/cached path bytes differ')
            require({k:v for k,v in candidate.items() if k!='id'}=={k:v for k,v in old['candidate'].items() if k!='id'},'A new parameter point entered')
            if key not in planned:
                counts=tasks[task]['contexts'][context]['counts'];subset_counts(counts,ids)
                planned[key]=dict(indices=ids,policy=job['decision_readout'],old=old,extensions={})
                cover.append(dict(task=task,gain_rule=rule,context=context,images=len(ids),blocks=coverage(counts,tasks[task]['plan']['features']['samples'],ids)))
            require(r not in planned[key]['extensions'] and job['decision_readout']==planned[key]['policy'],'Duplicate stream/readout change')
            planned[key]['extensions'][r]=dict(job=job['job'],candidate=candidate)
    require(len(jobs['jobs'])==6 and len(planned)==15 and all(set(x['extensions'])=={1,2} for x in planned.values())
        and sum(3*len(v['indices']) for v in planned.values())==2250,'All fifteen R3 identities/2250actual paths required')
    require({(t,rule) for t,rule,_ in planned}=={('3class','original'),('3class','mean_matched'),('4class','mean_matched')},'Changed fixed-gain scope')
    bound(reg['prior_ledger']);return reg,design,jobs,planned,tasks,cover


def preflight(registration,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output)
    if output.exists():raise FileExistsError('Preserve every prospective review')
    reg,_,jobs,planned,_,cover=load(registration)
    result=dict(schema='fixed_parameter_source_TRAIN_R3_choice_preflight_v1',status='verified',registration=binding(registration),
        run_id=jobs['run_id'],model_context_rule_identities=len(planned),expected_new_paths=1500,reused_cached_R1_paths=750,
        combined_actual_R3_paths_required=2250,coverage=cover,new_native_outcomes_read=False,held_human_outcomes_read=False,
        human_raw_rows_read=False,new_fits=0,new_native_paths=0,original_full_source_blocks_still_required=True,
        final_R10_confirmation=False,human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True)
    write_json(output,result);return result


def verify_bank(path,reg,jobs,planned):
    bank=read(path)
    require(bank['status']=='verified' and bank['schema']=='fixed_parameter_source_TRAIN_native_precision_extensions_v1'
        and bank['jobs_manifest_sha256']==reg['native_jobs']['sha256'] and bank['collector_sha256']==sha(ROOT/'tools/collect_native_precision.py'),
        'Complete independently collected extension bank required')
    require(bank['run_id']==jobs['run_id'] and len(bank['jobs'])==6 and all(j['status']=='verified' for j in bank['jobs'])
        and bank['native_data_paths']==1500 and not bank['final_R10_confirmation'],'Six full native gates and1500paths required')
    entries={(e['task'],e['gain_rule'],e['context'],e['reference_repeat']):e for e in bank['candidates']}
    require(len(entries)==len(bank['candidates'])==30 and set(entries)=={(*key,r) for key in planned for r in (1,2)},'Missing/duplicate extension')
    for key,e in entries.items():
        task,rule,name,r=key;p=planned[task,rule,name]
        require(e['candidate']==p['extensions'][r]['candidate'] and e['image_indices']==p['indices']
            and e['native_paths']==len(p['indices']) and e['native_repeats_per_image']==1
            and sha(e['endpoint_path'])==e['endpoint_sha256'] and not e['final_R10_confirmation'],'Changed/incomplete native extension')
    return bank,entries


def review(bank_path,registration,preflight_path,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output)
    if output.exists():raise FileExistsError('Preserve every reviewed outcome')
    proof=read(preflight_path)
    require(proof['status']=='verified' and proof['registration']==binding(registration) and not proof['new_native_outcomes_read'],
        'Prospective policy proof required before opening new outcomes')
    reg,design,jobs,planned,tasks,cover=load(registration);bank,entries=verify_bank(bank_path,reg,jobs,planned)
    frozen=bound(design['reference_bank']);references={};referencebindings={}
    for task in tasks:
        e=next(j for j in frozen['jobs'] if j['task']==task)
        require(e['readout_eligible'] and sha(e['endpoint_path'])==e['endpoint_sha256'],'Actual paired reference/controls changed')
        references[task]=[r for r in read_native(e['endpoint_path']) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)]
        require(len(references[task])==3*len(tasks[task]['plan']['features']['samples']),'Actual reference R3 incomplete')
        referencebindings[task]=binding(e['endpoint_path'])
    records=[]
    for key,p in sorted(planned.items()):
        task,rule,name=key;context,family=name.split('__');data=tasks[task];samples=data['plan']['features']['samples'];ids=p['indices']
        counts=data['contexts'][context]['counts'];old=p['old'];extensions=[entries[*key,r] for r in (1,2)]
        actual=read_native(old['endpoint_path'])
        require(len(actual)==len(ids) and all(r['repeat']==0 and r['setting']==old['candidate'] for r in actual),'Cached R1 is not exact')
        for e in extensions:
            rows=read_native(e['endpoint_path'])
            require(all(r['setting']==e['candidate'] for r in rows),'Wrong frozen extension setting')
            actual+=rows
        ref=[r for r in references[task] if r['index'] in ids]
        probabilities,paired=paired_R3(actual,ref,samples,ids,counts.shape[1],p['policy'])
        cc=subset_counts(counts,ids);a,b=score_R3(cc,probabilities,samples),score_R3(cc,paired,samples)
        noimage=score(cc,noimage_choices(counts,samples),samples)
        eligible=old['readout_eligible'] and all(e['readout_eligible'] for e in extensions)
        gain=1-a['choice_jsd']/b['choice_jsd'] if b['choice_jsd']>0 else 0.
        gate=R3_gate(a,b,counts.shape[1],eligible);stability=original_gate(counts,probabilities,paired,samples,ids)
        records.append(dict(task=task,gain_rule=rule,context=context,family=family,
            ownTRAIN_signature=data['contexts'][context]['context']['train_signature'],cached_R1=binding(old['endpoint_path']),
            extensions=[binding(e['endpoint_path']) for e in extensions],candidate=a,reference=b,noimage=noimage,
            original_model_gain=old['candidate']['gain'],actual_native_paths=len(actual),actual_repeats_per_image=3,
            readout_eligible=bool(eligible),pilot_gate_passed=gate,relative_jsd_gain=float(gain),
            supporting_larger_TRAIN_question=bool(gate and gain>=.05),original_source_stability=stability,
            eligible_for_held_scoring=bool(gate and stability['original_stability_pass']),final_model=False))
    summary={}
    for task in tasks:
        rules=[]
        for rule in sorted({r['gain_rule'] for r in records if r['task']==task}):
            rows=[r for r in records if r['task']==task and r['gain_rule']==rule]
            require(len(rows)==5,'No failed source context may be dropped')
            support=sum(r['supporting_larger_TRAIN_question'] for r in rows)
            rules.append(dict(gain_rule=rule,supporting_source_contexts=support,eligible_for_larger_TRAIN_question=support>=3,
                mean_choice_jsd=float(np.mean([r['candidate']['choice_jsd'] for r in rows])),
                mean_relative_jsd_gain=float(np.mean([r['relative_jsd_gain'] for r in rows])),
                mean_accuracy_mae=float(np.mean([r['candidate']['accuracy_mae'] for r in rows])),
                original_full_source_gates_passed=sum(r['original_source_stability']['original_stability_pass'] for r in rows)))
        selected=None;eligible=[r for r in rules if r['eligible_for_larger_TRAIN_question']]
        if eligible:
            best=min(r['mean_choice_jsd'] for r in eligible)
            tied=[r for r in eligible if r['mean_choice_jsd']<=best+.001]
            selected=next((r['gain_rule'] for r in tied if r['gain_rule']=='original'),tied[0]['gain_rule'])
        summary[task]=dict(rules=rules,next_larger_TRAIN_rule=selected,held_selection_performed=False,final_identity_selected=False)
    result=dict(schema='independent_fixed_parameter_source_TRAIN_R3_choice_review_v1',status='verified',created_at=datetime.now(timezone.utc).isoformat(),
        registration=binding(registration),prospective_preflight=binding(preflight_path),native_extensions_bank=binding(bank_path),
        actual_reference_R3_sources=referencebindings,records=records,summary=summary,coverage=cover,
        new_native_paths_reviewed=1500,cached_R1_paths_reused=750,combined_actual_model_paths=2250,
        original_full_source_blocks_still_required=True,held_human_outcomes_read=False,human_raw_rows_read=False,
        observer_fitting_performed=False,new_fits=0,new_native_paths=0,human_fit_accepted=False,final_R10_confirmation=False,
        goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_ledger=binding(preflight_path),all_prior_costs_retained=True)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','output'):p.add_argument('--'+n,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--preflight',action='store_true');g.add_argument('--bank',type=Path)
    p.add_argument('--preflight-proof',type=Path);a=p.parse_args()
    if not a.preflight and a.preflight_proof is None:p.error('Prospective proof required')
    r=preflight(a.registration,a.output) if a.preflight else review(a.bank,a.registration,a.preflight_proof,a.output)
    print(dict(status=r['status'],held_outcomes_read=False,goal_complete=False))
