"""Check actual original ownTRAIN references without reading a new native bank."""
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
from tools.native_step_behavior_inputs import (bind,bound,check_sources,reference_inputs,own_pilot_rows,
    native_readout_policy,human_counts,frequencies,choice_scores)
from tools.kaggle_parallel_vision import write_json


def run(registration,output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic();reg=read(registration);check_sources(reg)
    if output.exists():raise FileExistsError('Preserve every reference preflight')
    policy=bound(reg['policy']);geometry=bound(policy['original_observer_geometry'])
    ledger=bound(policy['reference_reporting_ledger']);seal=bound(policy['reference_reporting_TRAIN_review'])
    execution=bound(policy['native_execution']);design=bound(policy['native_design']);jobs=bound(execution['jobs_manifest'])
    if (seal['status']!='verified' or seal['observer_ledger']!=policy['reference_reporting_ledger']
            or ledger['registration']!=policy['original_observer_geometry']):raise ValueError('Original sealed reference required')
    for name,digest in geometry['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Original reporting geometry source changed')
    CPU_review=bound(policy['CPU_source_review']);CPU_inputs=bound(CPU_review['inputs']);checks=[]
    task_policies=dict(jobs=[dict(task=j['tasks'][0],decision_readout=j['decision_readout']) for j in jobs['jobs']])
    for task in ('3class','4class'):
        k=int(task[0]);protocol,pilot,samples,reference=reference_inputs(geometry,task)
        ref=reference['reference'];oldtask=bound(next(a['result'] for a in ledger['attempts'] if a['task']==task))
        human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(human)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in human})!=20:
            raise ValueError('Original complete cohort changed')
        CPU=bound(CPU_inputs['tasks'][task]);capsule=bound(design['tasks'][task]['manifest'])
        readout=native_readout_policy(task_policies,task);sources={samples[i]['source_id'] for i in pilot}
        for fold in protocol['tasks'][task]['folds']['source']:
            name='source_'+str(fold['fold']);train,proof=own_pilot_rows(human,fold,'source',sources)
            old=next(c for c in oldtask['contexts'] if c['name']==name)
            if proof!=old['TRAIN_proof']:raise ValueError('Original ownTRAIN reference support differs')
            CPU_context=next(c for c in CPU['contexts'] if c['name']==name)
            if CPU_context['TRAIN_proof']!=proof or bind(CPU_context['targets']['path'])!=CPU_context['targets']:
                raise ValueError('Parent direction ownTRAIN target origin differs')
            counts=human_counts(train,samples,k)
            with np.load(CPU_context['targets']['path'],allow_pickle=False) as data:
                np.testing.assert_array_equal(counts[pilot],data['full'])
            indices=[i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
            rows=[r for r in ref['rows'] if r['index'] in set(indices)]
            p,_,_=frequencies(rows,indices,samples,k,readout);scores=choice_scores(counts,p,samples,indices)
            fitted=bound(old['models']['reference']['TRAIN_result']);record=fitted['calibrations']['parametric']['training']
            if (fitted['status']!='TRAIN_calibration_locked' or fitted['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature']
                    or fitted['human_rows']!=len(train) or fitted['native_paths']!=len(rows)
                    or fitted['v29_objective']['original_TRAIN_margins']!=fold['human_human_margins']):
                raise ValueError('Reference maps/margins cannot be reused for this support')
            for current,original in (('human_matrix','human_response_matrix'),('model_matrix','native_response_matrix')):
                np.testing.assert_allclose(scores[current],record[original],rtol=0,atol=1e-12)
            for field in ('choice_jsd','accuracy_mae'):
                np.testing.assert_allclose(scores[field],record[field],rtol=0,atol=1e-12)
            heads={}
            for gamma,gamma_id in ((.25,'g025'),(.5,'g050')):
                c=capsule['contexts'][name+'__native_step_'+gamma_id]
                if (c['gamma']!=gamma or c['gamma_id']!=gamma_id or c['context']!=name
                        or c['ownTRAIN_signature_sha256']!=proof['original_ownTRAIN_signature']
                        or c['pilot_TRAIN_signature_sha256']!=proof['pilot_TRAIN_signature']
                        or c['allowed_TRAIN_source_ids']!=proof['source_ids']):
                    raise ValueError('New head/source/amplitude support differs')
                heads[gamma_id]=c['mapping_sha256']
            checks.append(dict(task=task,context=name,TRAIN_proof=proof,reference_native_paths=len(rows),
                reference_model=old['models']['reference']['TRAIN_result'],readout=readout,new_head_hashes=heads,
                original_margins_unchanged=True,original_reference_reusable_exactly=True))
    if len(checks)!=10:raise ValueError('All ten original source references required')
    value=dict(schema='native_step_observer_reference_preflight_v29',status='verified_reference_support_native_bank_pending',
        registered_at=datetime.now(timezone.utc).isoformat(),registration=bind(registration),checks=checks,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        native_bank_read=False,new_fits=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],contexts=len(r['checks']),new_fits=0,actual_process_seconds=r['actual_process_seconds'])))
