"""Replay incumbent TRAIN counts and input ticks without producer input code."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.pooled_observation import endpoint_valid
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def bound(spec):
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Bound input changed')
    return read(spec['path'])


def response_matrix(rows,human,k):
    cells=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in rows:
        if human and not endpoint_valid(row,'choice'):continue
        group=float(row['noise_level']),int(row['true_label_vision'] if human else row['label'])
        who=row['subject_id'] if human else 'native'
        choice=int(row['choice_vision'] if human else row['choice'])
        column=choice if choice>=0 else k if row['tie'] else k+1
        vector=np.zeros(k+2);vector[column]=1.
        cells[group][who][row['source_id']].append(vector)
    result=[]
    for group in sorted(cells):
        people=[]
        for sources in cells[group].values():
            people.append(np.mean([np.mean(repeats,axis=0) for repeats in sources.values()],axis=0))
        result.append(np.mean(people,axis=0))
    return sorted(cells),np.asarray(result)


def review(proof,output):
    tick,cpu=time.monotonic(),time.process_time()
    proof,output=Path(proof).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent preparation review')
    p=read(proof);reg=bound(p['registration'])
    if p['status']!='incumbent_inputs_verified_native_executor_preparation_pending':raise ValueError('Producer did not finish')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered source changed')
    goal=bound(reg['goal']);main=bound(reg['source_of_transfer']);job=next(j for j in main['jobs'] if j['tasks']==['3class'])
    oldsel=next(r for r in bound(reg['original_incumbent_TRAIN_selection'])['selection'] if r['context']=='source_0')
    if oldsel['contrast_fraction']!=.25 or oldsel['held_outcomes_used']:raise ValueError('Old selection differs')
    capspec=reg['human_capsule'];cap=HumanBridgeEvidenceCapsule(Path(capspec['path']).parent,capspec['sha256'],'3class',goal['tasks']['3class']['identity']['checkpoint_sha256'])
    if cap.cases['source_0']['mapping_sha256']!=reg['human_head_sha256']:raise ValueError('Different trained head')
    baseline,changed=reg['comparison'];point=job['native_plan']['candidates'][0]
    if (baseline['gain']!=16. or baseline['contrast']!=.25 or changed['gain']!=point['gain']
            or changed['contrast']!=.25*point['contrast'] or changed['circuit']!=point['circuit']
            or baseline['evidence_case']!='source_0' or changed['evidence_case']!='source_0'):
        raise ValueError('Unregistered relative Wang perturbation')
    edges=np.rint(500+np.arange(31)*10000/30).astype(int);widths=np.diff(edges)
    batches={b['index']:b for b in job['native_plan']['batches'] if b['phase']=='Wang_critic_guided_GP_R3_images'}
    programs=0
    for record in p['batch_programs']:
        setting=baseline if record['arm']=='baseline' else changed
        b=batches[record['batch_index']];raw=np.zeros((20,30,3));valid=[]
        for slot,item in enumerate(b['items']):
            if item is None:continue
            raw[slot]=cap.evidence('source_0',item);valid.append(slot)
        c=setting['contrast'];e=c*raw+(1-c)*raw.mean(2,keepdims=True)
        gain=40.*setting['gain']/cap.cases['source_0']['positive_scale95']
        schedule=np.zeros((30000,20,3));schedule[500:10500]=np.repeat((e*gain).transpose(1,0,2),widths,axis=0)
        if (hashlib.sha256(e.tobytes()).hexdigest()!=record['evidence_sha256']
                or hashlib.sha256(schedule.tobytes()).hexdigest()!=record['input_schedule_sha256']
                or gain!=record['gain_hz'] or valid!=record['valid_slots'] or schedule.max()*.0001>1):
            raise ValueError('Independently expanded Hz/tick/image/slot program differs')
        programs+=1
    confidence=read(ROOT/'research/MEAN_CONFIDENCE_TRANSFER_20261102.json');obs=bound(confidence['tasks']['3class']['plan']);oreg=bound(obs['registration'])
    protocol=bound(oreg['protocol']);fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='3class' and r['source_id'] in set(fold['train_ids'])]
    if training_signature(humans)!=p['original_ownTRAIN_signature']:raise ValueError('TRAIN signature differs')
    reference_bank=bound(oreg['reference_bank']);ref=next(e for e in reference_bank['jobs'] if e['task']=='3class')
    if sha(ref['endpoint_path'])!=ref['endpoint_sha256']:raise ValueError('Reference native rows changed')
    contrastplan=bound(confidence['tasks']['3class']['contrast_plan']);case=next(c for c in contrastplan['cases'].values() if c['context']=='source_0' and c['contrast_fraction']==.25)
    if sha(case['endpoint']['path'])!=case['endpoint']['sha256']:raise ValueError('Incumbent rows changed')
    groups,h=response_matrix(humans,True,3);checked={}
    for arm,source in (('visual_reference_R1',ref['endpoint_path']),('incumbent_R1',case['endpoint']['path'])):
        rows=[r for r in read_native(source) if r['source_id'] in set(fold['train_ids']) and r['repeat']==0]
        ng,m=response_matrix(rows,False,3)
        if ng!=groups:raise ValueError('Different original TRAIN conditions')
        middle=(h+m)/2
        values=dict(choice_jsd=float(np.mean(np.sum(.5*rel_entr(h,middle)+.5*rel_entr(m,middle),axis=1))/np.log(2)),
            accuracy_mae=float(np.mean([abs(h[i,label]-m[i,label]) for i,(_,label) in enumerate(groups)])),
            max_response_bias=float(np.max(abs(h[:,:3].mean(0)-m[:,:3].mean(0)))),tie_fraction=float(m[:,3].mean()),timeout_fraction=float(m[:,4].mean()))
        if any(abs(values[n]-p['cached_R1_TRAIN_metrics'][arm][n])>1e-12 for n in values):raise ValueError('Independent TRAIN counts differ')
        checked[arm]=values
    result=dict(status='verified_incumbent_preparation_not_new_human_fit',producer_proof=dict(path=str(proof),sha256=sha(proof)),
        registration=p['registration'],reviewer_sha256=sha(__file__),independent_tick_programs_replayed=programs,
        separate_human_TRAIN_supervision_verified=True,zero_image_normalization_or_probabilities=True,
        cached_R1_TRAIN_counts_independently_rebuilt=checked,held_outcomes_used=False,new_fit_calls=0,
        new_native_paths=0,native_submission_or_candidate_selection_allowed_by_this_review=False,
        next='Finish independent native source/plan/physics/collector/quota/storage preflight for both arms before any submit; then measured ownTRAIN comparison, not CPU/H transfer forecast.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--proof',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.proof,a.output);print(json.dumps(dict(status=r['status'],programs=r['independent_tick_programs_replayed'])))
