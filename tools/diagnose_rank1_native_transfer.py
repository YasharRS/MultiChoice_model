"""Localize the failed transfer using existing ownTRAIN neural/counter paths."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from tools.native_residual_behavior_inputs import bind,bound,checked_inputs,context_inputs
from tools.review_native_residual_observers import direct_probabilities,direct_scores
from tools.review_native_residual_rank1 import observed_counts
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/RANK1_TRANSFER_LOCALIZATION_20261103_v29.json'


def counter_probabilities(rows,ids,samples,k,slots,template_sha):
    count=np.zeros((len(samples),k+2),int);seen={};positions={i:j for j,i in enumerate(ids)}
    for row in rows:
        i,r=row['index'],row['repeat']
        if (i not in positions or r not in (0,1,2) or (i,r) in seen
                or any(row[n]!=samples[i][n] for n in ('source_id','label','noise_level'))
                or row['slot']!=slots[positions[i]][r]
                or row['CPU_stream_template_sha256']!=template_sha or row['full_native_Wang'] is not False):
            raise ValueError('Counter scope, actual stream or image alignment changed')
        choice,tie,timeout=row['choice'],row['tie'],row['timeout']
        if (type(choice) is not int or not -1<=choice<k or type(tie) is not bool or type(timeout) is not bool
                or int(choice>=0)+int(tie)+int(timeout)!=1):raise ValueError('Counter choices must be disjoint')
        count[i,choice if choice>=0 else k if tie else k+1]+=1;seen[i,r]=row
    if set(seen)!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Complete actual counter R3 required')
    return count/3.


def cosine(a,b,weights):
    dot=float(np.sum(weights[:,None]*a*b));aa=float(np.sum(weights[:,None]*a*a));bb=float(np.sum(weights[:,None]*b*b))
    return None if aa==0 or bb==0 else dot/np.sqrt(aa*bb)


def run(output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic();reg=read(REG)
    if output.exists():raise FileExistsError('Preserve every diagnostic attempt')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Preregistered diagnostic source changed')
    seal=bound(reg['native_behavioral_review']);newcounter=bound(reg['new_counter_bank']);newseal=bound(reg['new_counter_review'])
    oldcounter=bound(reg['old_counter_bank']);oldseal=bound(reg['old_counter_review']);native=bound(reg['native_bank'])
    if (seal['status']!='verified_available_invalid_preserved' or len(seal['invalid'])!=10
            or seal['checked'] or newseal['status']!='verified' or oldseal['status']!='verified'
            or newseal['bank']!=reg['new_counter_bank'] or oldseal['bank']!=reg['old_counter_bank']):
        raise ValueError('Exact independently reviewed scientific-negative inputs required')
    observer=bound(reg['observer_registration']);records=[];counter_records=[]
    for task in ('3class','4class'):
        k=int(task[0]);protocol,pilot,samples,reference,oldtask,bank,CPU,capsule=checked_inputs(observer,task,reg['native_bank']['path'])
        if bank!=native:raise ValueError('Native bank differs')
        humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        old=bound(next(v for v in oldcounter['tasks'] if Path(v['path']).parent.name==task))
        new=bound(next(v for v in newcounter['tasks'] if Path(v['path']).parent.name==task))
        if bind(CPU['Z']['path'])!=CPU['Z']:raise ValueError('Frozen proxy features changed')
        Z=np.load(CPU['Z']['path'],allow_pickle=False);position={i:j for j,i in enumerate(CPU['image_indices'])}
        for fold in protocol['tasks'][task]['folds']['source']:
            info=context_inputs(task,fold,humans,pilot,samples,reference,oldtask,bank,CPU,capsule)
            name=info['name'];owned=next(c for c in bank['candidates'] if c['task']==task and c['head_training_context']==name)
            ids=owned['image_indices'];counts=observed_counts(info['train'],samples,k)
            p,_=direct_probabilities(info['native'],ids,samples,k)
            rp,_=direct_probabilities([r for r in reference['rows'] if r['index'] in set(ids)],ids,samples,k)
            mass=counts[ids].sum(axis=1);weights=mass/mass.sum();human=counts[ids]/mass[:,None]
            center=np.eye(k)-np.ones((k,k))/k
            target=(human-rp[ids,:k])@center;actual=(p[ids,:k]-rp[ids,:k])@center
            case=capsule['contexts'][name+'__native_residual_rank1'];direction=Path(capsule['_local_manifest_path']).parent/case['direction_path']
            if sha(direction)!=case['direction_sha256']:raise ValueError('Learned proxy direction changed')
            planned=Z[[position[i] for i in ids]]@np.load(direction,allow_pickle=False)
            scored=next(c for c in seal['choice_recounts'] if c['task']==task and c['context']==name)
            records.append(dict(task=task,context=name,TRAIN_proof=info['TRAIN_proof'],native_choice_gate_passed=info['choice_gate_passed'],
                choice_scores=scored['raw'],choice_guard_differences=info['choice_guard_differences'],
                planned_correction_alignment_to_human_residual=cosine(planned,target,weights),
                actual_native_change_alignment_to_planned=cosine(actual,planned,weights),
                actual_native_change_alignment_to_human_residual=cosine(actual,target,weights)))
            head=next(bound(h) for h in new['heads'] if bound(h)['head_training_context']==name)
            if (head['image_indices']!=ids or head['original_ownTRAIN_signature']!=info['TRAIN_proof']['original_ownTRAIN_signature']
                    or head['pilot_TRAIN_signature']!=info['TRAIN_proof']['pilot_TRAIN_signature']
                    or head['stream_template']!=old['stream_template']):raise ValueError('Counter ownTRAIN/head/stream differs')
            for candidate in head['candidates']:
                if candidate['point_type']!='free_input_initial':continue
                original=next(c for c in old['candidates'] if c['id']==candidate['parent_initial_point'])
                if candidate['setting']!=original['setting'] or candidate['unit_point']!=original['unit_point']:
                    raise ValueError('Only the identical outcome-independent parameter setting may be paired')
                for ref in (candidate['endpoint'],original['endpoint']):
                    if bind(ref['path'])!=ref:raise ValueError('Counter payload bytes changed')
                newrows=[json.loads(s) for s in Path(candidate['endpoint']['path']).read_text().splitlines()]
                oldrows=[r for r in map(json.loads,Path(original['endpoint']['path']).read_text().splitlines()) if r['index'] in set(ids)]
                cp=counter_probabilities(newrows,ids,samples,k,head['slots'],head['stream_template']['sha256'])
                crp=counter_probabilities(oldrows,ids,samples,k,head['slots'],head['stream_template']['sha256'])
                scores={};guards={}
                for arm,prob in (('rank1_head',cp),('visual_head',crp)):
                    scores[arm],guards[arm]=direct_scores(counts,prob,samples,ids)
                counter_records.append(dict(task=task,context=name,initial_point=original['id'],setting=original['setting'],
                    head_only_counter_comparison=True,raw_choice_scores=scores,
                    guard_differences={n:guards['rank1_head'][n]-guards['visual_head'][n] for n in guards['rank1_head']}))
    if len(records)!=10 or len(counter_records)!=80:raise ValueError('All ten heads and eight matched initial settings required')
    output.mkdir();value=dict(schema='rank1_native_proxy_transfer_localization_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        registration=bind(REG),native_records=records,paired_simpler_counter_records=counter_records,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        interpretation='Descriptive same-cohort ownTRAIN failure localization; overlapping folds/R3 samples are not independent replications. Counter input-parameter families are not pooled. No best counter or parameter chosen here; no recurrence-causality claim.',
        new_Wang_paths=0,new_counter_paths=0,new_fits=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'report.json',value);return value


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=run(args.output)
    print(json.dumps(dict(status='ownTRAIN_localization_measured',native_views=len(result['native_records']),counter_views=len(result['paired_simpler_counter_records']),actual_process_seconds=result['actual_process_seconds'])))
