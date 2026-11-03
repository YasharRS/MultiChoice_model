"""OwnTRAIN-only choices for the paired NMDA test; no observer/held fitting."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import argparse
import csv
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from tools.propose_wang_bo_contexts import metrics
from tools.nmda_charge_image_api import read,bind,sha,DESIGN
from tools.kaggle_parallel_vision import write_json

GUARDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')
COMPARISONS=(('K3_H75','K3_H100'),('K3_W75','K3_W100'),('K4_W75','K4_W100'))


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered artifact changed')
    return read(spec['path'])


def own_rows(path,task,fold):
    result=[];allowed=set(fold['train_ids'])
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for source in csv.DictReader(f):
            # Filter metadata before reading/interpreting any behavioral outcome.
            if source['task']!=task or source['source_id'] not in allowed:continue
            r=dict(source)
            for n in ('decision_time_s','reaction_time_s','confidence_0_100','noise_level'):
                r[n]=float(r[n]) if r[n] else float('nan')
            for n in ('true_label_vision','choice_vision'):r[n]=int(r[n]) if r[n] else -1
            for n in ('valid_choice','valid_DT','valid_RT','valid_C'):
                if r[n] not in ('True','False'):raise ValueError('Original endpoint masks required')
                r[n]=r[n]=='True'
            result.append(r)
    if len(result)!=fold['train_rows'] or training_signature(result)!=fold['train_signature']:
        raise ValueError('Original ownTRAIN rows/signature changed')
    if len({r['subject_id'] for r in result})!=20:raise ValueError('All20 original subjects must remain')
    return result


def rows_for(entry,ids,task):
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Verified actual native endpoints changed')
    result=[];wanted=set(ids)
    with Path(entry['endpoint_path']).open() as f:
        for line in f:
            r=json.loads(line)
            if r.get('task')!=task or r.get('split')!='test_noisy' or r.get('index') not in wanted or r.get('repeat') not in (0,1,2):continue
            result.append(r)
    streams={}
    for r in result:
        key=r['index'],r['repeat']
        if key in streams:raise ValueError('Duplicated actual native path')
        streams[key]=tuple(r[n] for n in ('slot','source_id','label','noise_level','native_seed'))
        expected=entry.get('candidate',entry.get('locked_candidate'))
        if expected is not None and r['setting']!=expected:raise ValueError('Frozen actual input/circuit identity changed')
        if r['choice']>=0:
            if r['choice']>=int(task[0]) or r['tie'] or r['timeout']:raise ValueError('Invalid native decision categories')
        elif r['choice']!=-1 or bool(r['tie'])==bool(r['timeout']):raise ValueError('Tie/timeout must remain distinct')
    if set(streams)!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Full actual pairedR3 support required')
    if any(len({streams[i,r][0] for r in (0,1,2)})!=3 for i in ids):raise ValueError('Independent slots required')
    return result,streams


def inputs(registration,bank_path):
    reg=read(registration)
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered behavioral code changed: '+name)
    if tuple(reg['choice_guards'])!=GUARDS or reg['nonworse_tolerance']!=1e-12:raise ValueError('Original guards changed')
    design=bound(reg['design']);jobs=bound(reg['jobs_manifest'])
    protocol=bound(reg['protocol']);dataset=protocol['dataset']
    if sha(dataset['trials_path'])!=dataset['trials_sha256']:raise ValueError('Original25200 observations changed')
    bank=read(bank_path)
    if (bank['schema']!='verified_NMDA_area_fixed_image_factorial_R3_v29' or bank['status']!='verified'
            or bank['jobs_manifest']!=reg['jobs_manifest'] or bank['native_data_paths']!=1725
            or len(bank['jobs'])!=4 or any(j['status']!='verified' for j in bank['jobs'])):
        raise ValueError('Full independent native proof must precede human scoring')
    cells={};rows={};contexts={}
    for task in ('3class','4class'):
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        full=own_rows(dataset['trials_path'],task,fold)
        job=next(j for j in jobs['jobs'] if j['tasks']==[task])
        ids=job['native_plan']['coverage']['image_indices']
        new=[v for v in bank['candidates'] if v['task']==task]
        if any(v['image_indices']!=ids for v in new):raise ValueError('Factorial arms have different image support')
        old=bound(design['cached_K3_positive_R3_bank' if task=='3class' else 'cached_K4_reference_R10_bank'])
        if old['status']!='verified':raise ValueError('Independent cached reference required')
        reference=(next(c for c in old['candidates'] if c['candidate']['evidence_case']=='coupling_positive') if task=='3class'
                   else next(c for c in old['jobs'] if c['task']==task))
        sources=None
        for v in new+[reference]:
            if v is reference:key='K3_H100' if task=='3class' else 'K4_W100'
            else:key='K'+task[0]+'_'+('H' if v['human_supervised_connector'] else 'W')+v['point']
            rr,streams=rows_for(v,ids,task)
            from behavioral.research.case_locked_readout import require_row_policy
            for r in rr:require_row_policy(r,job['decision_readout'])
            these_sources={r['source_id'] for r in rr}
            if sources is None:sources=these_sources
            if these_sources!=sources or not sources.issubset(fold['train_ids']):raise ValueError('Foreign or unequal source support')
            rows[key]=rr;cells[key]=dict(task=task,entry=v,endpoint=bind(v['endpoint_path']),streams=streams)
        train=[r for r in full if r['source_id'] in sources]
        if len(train)!=20*len(ids) or len(sources)*5!=len(ids):raise ValueError('All five presented noise conditions and all20people required')
        contexts[task]=dict(fold=fold,train=train,ids=ids,pilot_TRAIN_signature=training_signature(train),source_ids=sorted(sources))
    for left,right in COMPARISONS:
        if cells[left]['streams']!=cells[right]['streams']:raise ValueError('Sensory identity/physical streams are not paired')
    return reg,bank,cells,rows,contexts


def screen(registration,bank_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every ownTRAIN comparison')
    cpu,tick=time.process_time(),time.monotonic();reg,bank,cells,rows,contexts=inputs(registration,bank_path)
    measured={};curves={}
    for key,cell in cells.items():
        task=cell['task'];context=contexts[task];k=int(task[0]);target=make_target(context['train'],k,norms=context['fold']['norms'])
        measured[key]=metrics(rows[key],k,target.matrix)
        from behavioral.pilot.observation import make_native
        matrix=make_native(rows[key],k).matrix
        curves[key]=dict(human_response_matrix=target.matrix.tolist(),model_response_matrix=matrix.tolist())
    cases=[]
    for name,reference in COMPARISONS:
        task=cells[name]['task'];context=contexts[task]
        guards={g:measured[name][g]<=measured[reference][g]+1e-12 for g in GUARDS}
        eligible=bool(cells[name]['entry']['readout_eligible'] and cells[reference]['entry']['readout_eligible'])
        cases.append(dict(task=task,context='source_0',cell=name,reference_cell=reference,
            candidate=cells[name]['entry']['candidate'],candidate_endpoint=cells[name]['endpoint'],reference_endpoint=cells[reference]['endpoint'],
            image_indices=context['ids'],pilot_source_ids=context['source_ids'],pilot_TRAIN_signature=context['pilot_TRAIN_signature'],
            original_ownTRAIN_signature=context['fold']['train_signature'],original_human_human_margins=context['fold']['human_human_margins'],
            candidate_metrics=measured[name],reference_metrics=measured[reference],choice_guards=guards,native_controls_eligible=eligible,
            eligible_for_matched_TRAIN_observer_calibration=eligible and all(guards.values())))
    result=dict(schema='paired_NMDA_and_factorial_ownTRAIN_choice_screen_v29',status='TRAIN_choice_screen_complete',
        registration=bind(registration),native_bank=bind(bank_path),cases=cases,all_cells=measured,response_matrices=curves,
        separate_tasks_and_training_scopes=True,source_contexts_only=True,observer_fits=0,held_human_outcomes_read=False,
        Wang_added_value_established=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','bank','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=screen(a.registration,a.bank,a.output)
    print(json.dumps(dict(status=r['status'],qualified=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in r['cases']))))
