"""Prospective TRAIN-only review of the single frozen-head gain control.

Pair the new native paths to BOTH the same head at its original gain and the
visual reference. The original pilot and full-source-block gates are reused;
neural timing/gaps remain diagnostics, never human DT/RT/confidence scores.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.drive_time_native_choice import (
    require,paired_choices,score,noimage_choices,subset_counts,coverage,original_gate,pilot_gate,followup_family,
)
from behavioral.research.case_locked_readout import require_row_policy
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json
from tools.review_drive_time_native_choices import binding,bound,load_plan,check_bank as check_original_bank


def require_gain_only(new,old):
    """A different head, readout/clock/circuit or extra setting is not this control."""
    require(set(new)==set(old) and {k:v for k,v in new.items() if k not in ('id','gain')}==
            {k:v for k,v in old.items() if k not in ('id','gain')},
            'Only gain and its descriptive candidate ID may change')
    require(new['id']=='drive-matched-'+new['evidence_case'] and
            np.isfinite(new['gain']) and new['gain']>0,'Explicit finite positive gain required')


def load_control(registration):
    reg=read(registration)
    require(reg['schema']=='prospective_drive_matched_native_TRAIN_choice_review_v1','Explicit gain-control review registration required')
    for name,digest in reg['source_sha256'].items():
        require(sha(ROOT/name)==digest,'Registered reviewer/source changed: '+name)
    control=bound(reg['control_registration']);jobs=bound(reg['native_jobs'])
    oldreg,oldjobs,oldplanned,tasks,_=load_plan(reg['original_choice_policy']['path'])
    require(binding(reg['original_choice_policy']['path'])==reg['original_choice_policy'], 'Original policy bytes changed')
    require(reg['reference_bank']==oldreg['reference_bank'] and reg['inputs']==oldreg['inputs'] and
            reg['protocol']==oldreg['protocol'],'Original reference/TRAIN/protocol changed')
    prior_review=bound(control['native_TRAIN_review'])
    require(prior_review['native_bank']==reg['same_head_original_gain_bank'], 'Different original-gain bank')
    oldbank,oldentries=check_original_bank(reg['same_head_original_gain_bank']['path'],oldreg,oldjobs,oldplanned)
    pre=bound(reg['independent_native_input_preflight'])
    require(pre['status']=='verified_not_submitted' and
            pre['jobs_manifest']['sha256']==reg['native_jobs']['sha256'], 'Exact immutable input preflight required')
    require(len(jobs['jobs'])==6 and all(j.get('current_drive_matched_input_control') for j in jobs['jobs']),
            'Six registered gain-control shards required')
    expected={key for key in oldplanned if key[1].split('__')[1]==control['objective_family_by_task'][key[0]]}
    require(len(expected)==19 and {t:sum(k[0]==t for k in expected) for t in tasks}==control['expected_contexts'],
            'Exactly9/10 previously qualified frozen heads required')
    planned={}
    for job in jobs['jobs']:
        task=job['tasks'][0];plan=job['native_plan']
        require(job['expected_version_number']==1 and not job['raw_human_records_included'] and
                job['human_bridge_registration']==reg['control_registration'],'Exact private frozen control required')
        for c in plan['candidates']:
            key=(task,c['evidence_case']);require(key in expected and key not in planned,'Changed/duplicate head scope')
            old=oldplanned[key];ids=plan['coverage']['image_indices_by_context'][key[1]]
            require_gain_only(c,old['candidate'])
            require(ids==old['indices'] and job['decision_readout']==old['policy'],
                    'Same pilot images, physical streams and decision policy required')
            planned[key]=dict(indices=ids,candidate=c,old_candidate=old['candidate'],policy=old['policy'],job=job['job'])
    require(set(planned)==expected and sum(len(v['indices']) for v in planned.values())==1005,
            'All19heads/1005new native paths required')
    cover=[]
    for (task,name),plan in sorted(planned.items()):
        context,family=name.split('__');data=tasks[task];counts=data['contexts'][context]['counts']
        subset_counts(counts,plan['indices'])
        cover.append(dict(task=task,context=context,family=family,images=len(plan['indices']),
                          blocks=coverage(counts,data['plan']['features']['samples'],plan['indices'])))
    bound(reg['prior_ledger'])
    return reg,jobs,planned,tasks,cover,oldbank,oldentries


def check_bank(path,reg,jobs,planned):
    bank=read(path)
    require(bank.get('schema')=='drive_matched_native_TRAIN_gain_control_bank_v1' and bank.get('status')=='verified',
            'Full independently verified gain-control bank required before outcome access')
    require(bank['run_id']==jobs['run_id'] and bank['jobs_manifest_sha256']==reg['native_jobs']['sha256'] and
            bank['collector_sha256']==sha(ROOT/'tools/collect_drive_matched_native.py'), 'Changed native source/run identity')
    require(len(bank['jobs'])==6 and all(j['status']=='verified' for j in bank['jobs']) and
            bank['native_data_paths']==1005 and not bank['final_R10_confirmation'], 'All six gates and1005 paths required')
    entries={(e['task'],e['context']):e for e in bank['candidates']}
    require(len(entries)==len(bank['candidates']) and set(entries)==set(planned),'Native head coverage changed')
    for key,e in entries.items():
        p=planned[key]
        require(e['candidate']==p['candidate'] and e['image_indices']==p['indices'] and e['native_paths']==len(p['indices']) and
                e['native_repeats_per_image']==1 and e['fold_specific_head'] and
                not e['full_presented_stimulus_coverage'] and not e['final_R10_confirmation'] and
                sha(e['endpoint_path'])==e['endpoint_sha256'], 'Changed/incomplete control entry')
    return bank,entries


def neural_diagnostic(rows,counts,samples,indices=None):
    """Only actual unique decisions; never create latencies/gaps for silence."""
    allowed=set(indices) if indices is not None else None
    mass=counts.sum(axis=1);groups={};used=set()
    for row in rows:
        i=row['index']
        if allowed is not None and i not in allowed:continue
        require(i not in used,'Duplicate neural diagnostic image');used.add(i)
        if row['choice']<0 or row['tie'] or row['timeout']:continue
        latency,gap=float(row['L_s']),float(row['gap_hz'])
        require(np.isfinite(latency) and latency>=0 and np.isfinite(gap), 'Finite actual neural measurements required')
        require(mass[i]>0,'Diagnostic image lacks ownTRAIN mass')
        sample=samples[i];key=(float(sample['noise_level']),int(sample['label']))
        groups.setdefault(key,[]).append((latency,gap,float(mass[i])))
    values=[]
    for (noise,label),data in sorted(groups.items()):
        x=np.asarray(data)
        values.append(dict(noise=noise,label=label,actual_unique_paths=len(data),
            mean_neural_L_s=float(np.average(x[:,0],weights=x[:,2])),
            mean_neural_gap_hz=float(np.average(x[:,1],weights=x[:,2]))))
    return dict(conditional_on_actual_unique_choices=True,neural_time_is_not_human_DT_RT=True,
        missing_decisions_not_imputed=True,actual_unique_paths=sum(v['actual_unique_paths'] for v in values),groups=values,
        class_noise_balanced_mean_neural_L_s=float(np.mean([v['mean_neural_L_s'] for v in values])) if values else None,
        class_noise_balanced_mean_gap_hz=float(np.mean([v['mean_neural_gap_hz'] for v in values])) if values else None)


def preflight(registration,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output)
    if output.exists():raise FileExistsError('Preserve every preflight')
    reg,jobs,planned,tasks,cover,_,_=load_control(registration)
    result=dict(schema='drive_matched_native_TRAIN_choice_preflight_v1',status='verified',registration=binding(registration),
        run_id=jobs['run_id'],contexts=len(planned),new_native_paths_planned=1005,coverage=cover,
        new_native_outcomes_read=False,held_human_outcomes_read=False,human_rows_opened=False,
        same_head_original_gain_control_verified=True,original_block_gate_not_replaced=True,
        no_new_head_or_gain_selection=True,new_fits=0,new_native_paths=0,goal_complete=False,
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


def review(bank_path,registration,preflight_path,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output)
    if output.exists():raise FileExistsError('Preserve every review')
    proof=read(preflight_path)
    require(proof['status']=='verified' and proof['registration']==binding(registration) and
            not proof['new_native_outcomes_read'],'Valid prospective preflight required before native outcomes')
    reg,jobs,planned,tasks,cover,oldbank,oldentries=load_control(registration)
    bank,entries=check_bank(bank_path,reg,jobs,planned)
    reference={};original=bound(reg['reference_bank'])
    for task,data in tasks.items():
        spec=next(j for j in original['jobs'] if j['task']==task)
        require(spec['readout_eligible'] and sha(spec['endpoint_path'])==spec['endpoint_sha256'], 'Reference controls or bytes changed')
        rows=[r for r in read_native(spec['endpoint_path']) if r['repeat']==0 and r['split']=='test_noisy']
        reference[task]={r['index']:r for r in rows}
        n=len(data['plan']['features']['samples'])
        require(len(rows)==len(reference[task])==n and set(reference[task])==set(range(n)), 'Exact full referenceR1 required')
    records=[]
    for (task,name),entry in sorted(entries.items()):
        context,family=name.split('__');data=tasks[task];samples=data['plan']['features']['samples']
        counts=data['contexts'][context]['counts'];plan=planned[task,name];ids=plan['indices']
        actual=read_native(entry['endpoint_path']);oldentry=oldentries[task,name];older=read_native(oldentry['endpoint_path'])
        ref=[reference[task][i] for i in ids]
        for rows,candidate in [(actual,plan['candidate']),(older,plan['old_candidate'])]:
            require(all(r['candidate']==candidate['id'] and r['setting']==candidate for r in rows),'Changed head/gain native responses')
        for row in actual+older+ref:require_row_policy(row,plan['policy'])
        p,prior=paired_choices(actual,older,samples,ids,counts.shape[1])
        same,visual=paired_choices(actual,ref,samples,ids,counts.shape[1]);require(np.array_equal(p,same),'Different actual outcomes in pairing')
        cc=subset_counts(counts,ids);candidate=score(cc,p,samples);oldscore=score(cc,prior,samples);baseline=score(cc,visual,samples)
        noimage=score(cc,noimage_choices(counts,samples),samples)
        gate=pilot_gate(candidate,baseline,counts.shape[1],entry['readout_eligible'])
        stability=original_gate(counts,p,visual,samples,ids)
        common=set.intersection(*[{r['index'] for r in rows if r['choice']>=0 and not r['tie'] and not r['timeout']} for rows in (actual,older,ref)])
        common_diagnostics={label:neural_diagnostic(rows,counts,samples,common) for label,rows in [('matched_gain',actual),('original_gain',older),('visual_reference',ref)]}
        records.append(dict(task=task,context=context,family=family,
            ownTRAIN_signature=data['contexts'][context]['context']['train_signature'],
            endpoint=binding(entry['endpoint_path']),original_gain_endpoint=binding(oldentry['endpoint_path']),
            new_gain=plan['candidate']['gain'],original_gain_value=plan['old_candidate']['gain'],native_paths=len(ids),
            candidate=candidate,reference=baseline,original_gain=oldscore,noimage=noimage,
            readout_eligible=bool(entry['readout_eligible']),pilot_gate_passed=gate,
            relative_jsd_gain=float(1-candidate['choice_jsd']/baseline['choice_jsd']) if baseline['choice_jsd']>0 else 0.,
            matched_minus_original_gain=dict(choice_jsd=candidate['choice_jsd']-oldscore['choice_jsd'],
                accuracy_mae=candidate['accuracy_mae']-oldscore['accuracy_mae'],unique_fraction=candidate['unique_fraction']-oldscore['unique_fraction']),
            original_source_stability=stability,eligible_for_held_scoring=bool(gate and stability['original_stability_pass']),
            neural={label:neural_diagnostic(rows,counts,samples) for label,rows in [('matched_gain',actual),('original_gain',older),('visual_reference',ref)]},
            common_unique_images=sorted(common),common_unique_neural=common_diagnostics,final_model=False))
    summary={task:dict(followup_family([r for r in records if r['task']==task]),
        registered_family=reg['family_by_task'][task],no_gain_variant_winner_selected=True) for task in tasks}
    result=dict(schema='independent_drive_matched_native_ownTRAIN_choice_review_v1',status='verified',created_at=datetime.now(timezone.utc).isoformat(),
        registration=binding(registration),prospective_preflight=binding(preflight_path),native_bank=binding(bank_path),
        same_head_original_gain_bank=reg['same_head_original_gain_bank'],records=records,summary=summary,
        actual_new_native_paths_reviewed=sum(r['native_paths'] for r in records),cached_old_paths_are_not_new_repetitions=True,
        original_full_source_blocks_still_required=True,held_human_outcomes_read=False,human_rows_opened=False,
        observer_fitting_performed=False,new_fits=0,new_native_paths=0,human_fit_accepted=False,
        final_R10_confirmation=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,prior_ledger=binding(preflight_path),all_prior_costs_retained=True)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--preflight',action='store_true');group.add_argument('--bank',type=Path)
    p.add_argument('--preflight-proof',type=Path)
    a=p.parse_args()
    if not a.preflight and a.preflight_proof is None:p.error('--preflight-proof required before reviewing a bank')
    r=preflight(a.registration,a.output) if a.preflight else review(a.bank,a.registration,a.preflight_proof,a.output)
    print(dict(status=r['status'],held_outcomes_read=r['held_human_outcomes_read'],goal_complete=False))
