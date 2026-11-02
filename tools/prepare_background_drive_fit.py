"""Cache original ownTRAIN targets and frozen reference report mappings.

This is sufficient-statistic preparation only: no parameter search, fit,
bootstrap, held scoring or neural run. It lets the bounded selection worker
read exactly the permitted targets instead of repeatedly parsing old banks.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from datetime import datetime,timezone
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha,write
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.research.background_drive_fit import target_summary,score
from tools.fit_current_R10_human import checked_inputs
from tools.screen_collapsing_readout import inner_blocks

FIELDS=('index','source_id','label','noise_level','repeat','slot','native_seed','choice','tie','timeout','L_s','gap_hz','setting')


def compact(rows):return [{n:r[n] for n in FIELDS} for r in rows]


def prepare(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Do not overwrite or regenerate a target cache silently')
    tick=time.monotonic();base=ROOT.parent/'work/pooled_human_fit_20261101'
    previous=read(base/'shared_variability_initial_fit_01/outer_ledger.json');previous_plan=read(previous['plan_path'])
    if previous['status']!='complete' or sha(previous['plan_path'])!=previous['plan_sha256']:raise ValueError('Original converged cached report fits required')
    protocol,reference,native=checked_inputs(previous_plan['protocol'],previous_plan['reference'])
    human=read_rows(protocol['dataset']['trials_path']);output.mkdir(parents=True)
    result=dict(schema='ownTRAIN_background_target_cache_v1',status='preparing',recorded_at=datetime.now(timezone.utc).isoformat(),
        protocol=dict(path=previous_plan['protocol'],sha256=sha(previous_plan['protocol'])),
        reference_bank=dict(path=previous_plan['reference'],sha256=sha(previous_plan['reference'])),tasks={},
        new_observer_fits=0,new_neural_simulations=0,model_selection_performed=False,held_outcomes_scored=False,goal_complete=False)
    for task in ('3class','4class'):
        k=int(task[0]);people=[r for r in human if r['task']==task]
        attempt=next(a for a in previous['attempts'] if a['task']==task)
        if attempt['returncode']!=0 or sha(attempt['result_path'])!=attempt['result_sha256']:raise ValueError('Original fit result changed')
        original=read(attempt['result_path'])
        baseline=compact([r for r in native[task]['rows'] if r['repeat']==0])
        if len(baseline)!=180*k or {r['index'] for r in baseline}!=set(range(180*k)):raise ValueError('Exact complete repeat0 required')
        contexts=[]
        for grouping in ('source','subject'):
            field='source_id' if grouping=='source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train_ids=set(fold['train_ids']);held_ids=set(fold['validation_ids'])
                if train_ids&held_ids or train_ids|held_ids!={r[field] for r in people}:raise ValueError('Original grouped split differs')
                train=[r for r in people if r[field] in train_ids]
                if training_signature(train)!=fold['train_signature']:raise ValueError('OwnTRAIN identity changed')
                old=next(c for c in original['contexts'] if c['grouping']==grouping and c['fold']==fold['fold'])
                ref=old['cases']['unchanged'];cache=read(ref['path'])
                if sha(ref['path'])!=ref['sha256'] or cache['status']!='converged' or cache['train_signature']!=fold['train_signature']:
                    raise ValueError('Reference observations were not fitted only to this TRAIN')
                target=target_summary(make_target(train,k,norms=fold['norms']));sources=sorted({r['source_id'] for r in train})
                n=make_native([r for r in baseline if r['source_id'] in set(sources)],k)
                for kind,c in cache['calibrations'].items():
                    checked=score(target,n,c)
                    if c['status']!='converged' or any(abs(checked[m]-c['training'][m])>1e-10 for m in ('total','choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae')):
                        raise ValueError('Prepared TRAIN summary no longer reproduces cached original score')
                blocks=[]
                for block in inner_blocks(train,k):
                    subset=[r for r in train if r['source_id'] in block]
                    blocks.append(dict(sources=sorted(block),target=target_summary(make_target(subset,k,norms=fold['norms']))))
                contexts.append(dict(grouping=grouping,fold=fold['fold'],train_signature=fold['train_signature'],
                    sources=sources,target=target,inner_blocks=blocks,reference_case=ref,
                    reference_calibrations=cache['calibrations'],held_outcomes_included=False))
        file=output/(task+'.json')
        write(file,dict(schema='ownTRAIN_background_task_cache_v1',task=task,human_rows=len(people),contexts=contexts,
            reference_native=baseline,reference_readout_eligible=native[task]['entry']['readout_eligible'],
            native_reference_identity=native[task]['entry']['locked_candidate'],new_fits=0,held_outcomes_included=False))
        result['tasks'][task]=dict(path=str(file),sha256=sha(file),contexts=len(contexts),human_rows=len(people))
    result.update(status='prepared_original_TRAIN_summaries_only',preprocessing_wall_seconds=time.monotonic()-tick,
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_background_drive_fit.py','behavioral/research/background_drive_fit.py',
            'behavioral/research/pooled_protocol.py','behavioral/research/pooled_observation.py','behavioral/pilot/observation.py',
            'tools/screen_collapsing_readout.py')})
    write(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=prepare(a.output);print(json.dumps(dict(status=r['status'],wall_seconds=r['preprocessing_wall_seconds'],tasks=r['tasks'])))
