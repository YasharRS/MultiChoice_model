"""Seal actual Goal33 ownTRAIN J and constraints without any observer refit."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_goal33_native_point import prepare,read,bind,bound,sha,reference_identity,reuse_reference
from tools.review_nmda_charge_observers import verify_one
from tools.review_wang_bo_observers import check_calibration
from tools.kaggle_parallel_vision import write_json

GUARDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')


def independent_J(raw,m):
    choice=.5*(raw['choice_jsd']/m['choice_jsd']+raw['accuracy_mae']/m['accuracy'])
    timing=.5*(raw['DT_mean_mae_s']/m['DT']+raw['RT_mean_mae_s']/m['RT'])
    confidence=raw['C_mean_mae']/m['C']
    return dict(total=float((choice+timing+confidence)/3),choice_component=float(choice),
        time_component=float(timing),confidence_component=float(confidence))


def review(fits,registration,bank_path,output):
    fits,registration,bank_path,output=map(lambda p:Path(p).resolve(),(fits,registration,bank_path,output))
    if output.exists():raise FileExistsError('Preserve each actual-score independent seal')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);bank=read(bank_path)
    if len(bank['candidates'])!=6 or bank['status']!='verified':raise ValueError('Complete initial six native points required')
    records=[];calibrations={};summaries={};score_paths=[]
    for task in ('3class','4class'):
        summary=[]
        for index in range(3):
            path=fits/task/f'p{index}'/'result.json';r=read(path);score_paths.append(bind(path))
            if (r['schema']!='goal33_actual_native_ownTRAIN_point_objective_v1'
                    or r['registration']!=bind(registration) or r['native_bank']!=bind(bank_path)
                    or r['reference_bank']!=bind(bank_path) or r['status'] not in ('valid','measured_infeasible')
                    or r['held_human_outcomes_read'] or not r['actual_native_objective']
                    or r['score_is_surrogate_prediction'] or r['source_sha256']!=reg['source_sha256']):
                raise ValueError('Only this registered actual native ownTRAIN score may be imported')
            d=prepare(registration,bank_path,bank_path,task,r['parameter_key'])
            if (r['unit_point']!=d['entry']['kinetic_point']['unit_point']
                    or r['original_TRAIN_signature']!=d['fold']['train_signature']
                    or r['human_TRAIN_rows']!=len(d['train']) or r['ownTRAIN_native_paths']!=len(d['rows'])
                    or not r['native_controls_eligible'] or not d['gate']['controls_eligible']):
                raise ValueError('Wrong native head/data/context/control support')
            for arm in ('candidate','reference'):
                for name in GUARDS:np.testing.assert_allclose(r['choice_metrics'][arm][name],d['models'][arm][name],rtol=0,atol=1e-12)
            deltas={n:float(d['models']['candidate'][n]-d['models']['reference'][n]-1e-12) for n in GUARDS}
            feasible=all(v<=0 for v in deltas.values())
            if (r['choice_feasible']!=feasible or r['status']!=('valid' if feasible else 'measured_infeasible')
                    or r['choice_guards']!=d['gate']['guards']):raise ValueError('Observer improvement rescued a failed native guard')
            for name,value in deltas.items():np.testing.assert_allclose(r['choice_guard_deltas'][name],value,rtol=0,atol=1e-15)
            # The original center cache is byte-exact across all three points.
            cache=bound(r['reference_observer_cache']);identity=reference_identity(d,task,registration)
            reused,cache_binding=reuse_reference(Path(r['reference_observer_cache']['path']).parent,identity)
            if (reused['result']!=r['reference_calibration'] or cache_binding!=r['reference_observer_cache']
                    or r['reference_observer_reused']!=(index>0)):
                raise ValueError('Reference calibration identity/reuse changed')
            for arm,native in (('reference',d['reference']),('candidate',d['rows'])):
                spec=r[arm+'_calibration'];saved=bound(spec);folder=Path(spec['path']).parent
                if spec['sha256'] not in calibrations:
                    certificate=read(folder/'independent_replay.json')
                    if (certificate['result']!=spec or certificate['status']!='independently_replayed_TRAIN_calibration'
                            or saved['status']!='TRAIN_calibration_locked'):
                        raise ValueError('Missing valid independent calibration certificate')
                    if task=='3class':
                        proof=verify_one(folder,spec,d['train'],native,d['fold'],3)
                        raw=proof['families']['M1']['raw']
                    else:
                        proof=check_calibration(d['train'],native,4,d['fold'],saved['calibrations']['parametric'])
                        raw=proof['replay']['raw']
                    value=independent_J(raw,d['fold']['human_human_margins'])
                    for name,number in value.items():np.testing.assert_allclose(number,certificate['objective'][name],rtol=0,atol=1e-9)
                    calibrations[spec['sha256']]=dict(result=spec,certificate=bind(folder/'independent_replay.json'),
                        independently_replayed_raw=raw,objective=value,convergence_and_matched_freedom_verified=True)
                value=calibrations[spec['sha256']]['objective']
                expected=r['objective_details'] if arm=='candidate' else r['matched_reference_objective']
                for name,number in value.items():np.testing.assert_allclose(number,expected[name],rtol=0,atol=1e-9)
            actual=calibrations[r['candidate_calibration']['sha256']]['objective']['total']
            np.testing.assert_allclose(actual,r['objective'],rtol=0,atol=1e-9)
            center=calibrations[r['reference_calibration']['sha256']]['objective']['total']
            np.testing.assert_allclose(actual-center,r['candidate_minus_reference_J'],rtol=0,atol=1e-9)
            record=dict(task=task,point=index,status=r['status'],result=bind(path),parameter_key=r['parameter_key'],
                unit_point=r['unit_point'],J=actual,center_J=center,choice_feasible=feasible,
                constraints=deltas,failed_guards=[name for name,value in deltas.items() if value>0],
                raw=calibrations[r['candidate_calibration']['sha256']]['independently_replayed_raw'],
                human_ownTRAIN_rows=len(d['train']),native_ownTRAIN_paths=len(d['rows']),
                original_TRAIN_signature=d['fold']['train_signature'],measured_R1_noise_unresolved=r['noise_variance'] is None)
            records.append(record);summary.append(record)
        summaries[task]=summary
    if len(calibrations)!=6:raise ValueError('Exactly six unique calibrations: two centers plus four candidate observers')
    result=dict(schema='independent_goal33_initial_actual_J_constraints_review_v1',status='verified',
        reviewed_at=datetime.now(timezone.utc).isoformat(),registration=bind(registration),native_bank=bind(bank_path),
        records=records,task_summaries=summaries,unique_independently_replayed_calibrations=list(calibrations.values()),
        scientific_counts=dict(feasible=sum(r['choice_feasible'] for r in records),measured_infeasible=sum(not r['choice_feasible'] for r in records)),
        raw_human_outcomes_scope='Original source0 ownTRAIN only; held metadata filtered before human outcomes',
        constraints_direction='candidate-reference-1e-12 <=0',no_observer_rescue=True,
        new_fits=0,new_native_paths=0,held_human_outcomes_read=False,
        score_receipts=score_paths,review_source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        best_promoted=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fits','registration','bank','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();r=review(args.fits,args.registration,args.bank,args.output)
    print(json.dumps(dict(status=r['status'],counts=r['scientific_counts'])))
