"""Replay actual shared-transfer ownTRAIN scores, without refitting or held data.

Keep the old reference and the fixed best-parent comparison separate. A lower
J cannot rescue failed native controls or any original separate choice guard.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_class_shared_coupling import prepare,read,bind,bound,reference_identity,reuse_reference
from tools.review_goal33_native_scores import independent_J,GUARDS
from tools.review_nmda_charge_observers import verify_one
from tools.review_wang_bo_observers import check_calibration
from tools.kaggle_parallel_vision import write_json
from behavioral.research.class_shared_coupling_contract import BANK_SCHEMA


def deltas_and_status(score,data):
    """Observer quality never changes independently measured choice eligibility."""
    if (score['parameters']!=data['entry']['coupling_point']['parameters']
            or score['actual_output_head_sha256']!=data['entry']['candidate']['mapping_sha256']
            or score.get('human_supervised_connector') is not True):
        raise ValueError('Effective human-TRAIN transfer identity changed')
    deltas={n:float(data['models']['candidate'][n]-data['models']['reference'][n]-1e-12) for n in GUARDS}
    for arm in ('candidate','reference'):
        for n in GUARDS:
            np.testing.assert_allclose(score['choice_metrics'][arm][n],data['models'][arm][n],rtol=0,atol=1e-12)
    for n in GUARDS:np.testing.assert_allclose(score['choice_guard_deltas'][n],deltas[n],rtol=0,atol=1e-15)
    eligible=data['gate']['controls_eligible'];feasible=all(v<=0 for v in deltas.values())
    if score['native_controls_eligible']!=eligible:raise ValueError('Native control eligibility changed')
    if not eligible:
        if (score['status']!='native_control_infeasible' or score['objective'] is not None
                or score['observer_fits_started']):raise ValueError('Failed controls received an objective')
    elif (score['status'] not in ('valid','measured_infeasible')
            or (score['status']=='valid')!=feasible or score['choice_feasible']!=feasible):
        raise ValueError('Invalid calibration or failed choice guard cannot become a valid fit')
    return deltas,eligible


def comparison_values(candidate,reference,parent):
    # A gain over the old center is not necessarily a gain over the best parent.
    return dict(J=candidate,reference_J=reference,fixed_parent_J=parent,
        relative_J_improvement_vs_reference=(reference-candidate)/reference,
        relative_J_improvement_vs_fixed_parent=(parent-candidate)/parent)


def review(handoff_path,output):
    if Path(output).exists():raise FileExistsError('Preserve each independent native score review')
    cpu,tick=time.process_time(),time.monotonic();handoff=read(handoff_path)
    if (handoff.get('schema')!='goal33_class_shared_Ax_verified_native_tell_handoff_v33'
            or handoff['status']!='ready_for_Ax_host_tell' or handoff['held_outcomes_used']
            or len(handoff['measurements'])!=6):raise ValueError('One complete new-family native wave required')
    registration=handoff['analysis_registration'];reg=bound(registration)
    bank=bound(handoff['native_bank']);bound(handoff['reference_bank']);requests=bound(handoff['Ax_requests'])
    if bank.get('schema')!=BANK_SCHEMA or bank['status']!='verified':
        raise ValueError('Full independently verified new-family bank required')
    records=[];calibrations={};seen=set();counts={'3class':0,'4class':0}
    for item in handoff['measurements']:
        score=bound(item['result']);task=score['task']
        if (score.get('schema')!='goal33_class_shared_actual_native_ownTRAIN_objective_v33'
                or task not in counts or score['registration']!=registration
                or score['native_bank']!=handoff['native_bank'] or score['reference_bank']!=handoff['reference_bank']
                or score['held_human_outcomes_read'] or score['score_is_surrogate_prediction']
                or not score['actual_native_objective'] or score['source_sha256']!=reg['source_sha256']
                or score['noise_variance'] is not None or score['constraint_noise_variances'] is not None):
            raise ValueError('Only exact actual source0 TRAIN measurements with unknown R1 noise allowed')
        owned=[p for p in requests['tasks'][task]['candidates'] if p['trial_index']==item['trial_index']]
        key=(task,score['parameter_key'])
        if (key in seen or len(owned)!=1 or owned[0]['parameter_key']!=key[1]
                or owned[0]['parameters']!=score['parameters']):raise ValueError('Duplicate or foreign pending request')
        seen.add(key);counts[task]+=1
        data=prepare(registration['path'],handoff['native_bank']['path'],handoff['reference_bank']['path'],task,key[1])
        if (score['original_TRAIN_signature']!=data['fold']['train_signature']
                or score['original_TRAIN_margins']!=data['fold']['human_human_margins']
                or score['human_TRAIN_rows']!=len(data['train']) or score['ownTRAIN_native_paths']!=len(data['rows'])):
            raise ValueError('Original human/native ownTRAIN support changed')
        deltas,eligible=deltas_and_status(score,data)
        record=dict(task=task,trial_index=item['trial_index'],result=item['result'],status=score['status'],
            parameters=score['parameters'],parameter_key=key[1],native_controls_eligible=eligible,
            choice_deltas=deltas,failed_choice_guards=[n for n,v in deltas.items() if v>0],J=None,
            ownTRAIN_images=len({r['index'] for r in data['rows']}),human_TRAIN_rows=len(data['train']))
        if eligible:
            identity=reference_identity(data,task,registration['path'])
            reused,binding=reuse_reference(Path(score['reference_observer_cache']['path']).parent,identity)
            if reused['result']!=score['reference_calibration'] or binding!=score['reference_observer_cache']:
                raise ValueError('Original byte-exact reference observer cache changed')
            values={};raws={}
            for arm,native in (('reference',data['reference']),('candidate',data['rows'])):
                spec=score[arm+'_calibration'];saved=bound(spec);folder=Path(spec['path']).parent
                if spec['sha256'] not in calibrations:
                    certificate=read(folder/'independent_replay.json')
                    if (certificate['result']!=spec or certificate['status']!='independently_replayed_TRAIN_calibration'
                            or saved['status']!='TRAIN_calibration_locked'):
                        raise ValueError('Valid byte-exact calibration certificate required')
                    if task=='3class':raw=verify_one(folder,spec,data['train'],native,data['fold'],3)['families']['M1']['raw']
                    else:raw=check_calibration(data['train'],native,4,data['fold'],saved['calibrations']['parametric'])['replay']['raw']
                    value=independent_J(raw,data['fold']['human_human_margins'])
                    for n,x in value.items():np.testing.assert_allclose(x,certificate['objective'][n],rtol=0,atol=1e-9)
                    calibrations[spec['sha256']]=dict(result=spec,certificate=bind(folder/'independent_replay.json'),raw=raw,objective=value)
                values[arm]=calibrations[spec['sha256']]['objective'];raws[arm]=calibrations[spec['sha256']]['raw']
                expected=score['objective_details'] if arm=='candidate' else score['matched_reference_objective']
                for n,x in values[arm].items():np.testing.assert_allclose(x,expected[n],rtol=0,atol=1e-9)
            np.testing.assert_allclose(values['candidate']['total'],score['objective'],rtol=0,atol=1e-9)
            parent=bound(reg['families'][task]['parent_measurement'])
            record.update(**comparison_values(values['candidate']['total'],values['reference']['total'],parent['objective']),
                raw=raws,components=values)
        records.append(record)
    if counts!={'3class':3,'4class':3}:raise ValueError('One full three-point native wave per task required')
    result=dict(schema='independently_replayed_shared_coupling_native_wave_v33',status='verified',
        handoff=bind(handoff_path),registration=registration,records=records,calibrations=list(calibrations.values()),
        held_human_outcomes_read=False,new_fits=0,new_native_paths=0,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,review_source=bind(__file__),best_promoted=False,human_fit_accepted=False,goal_complete=False)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handoff',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();value=review(args.handoff,args.output)
    print(json.dumps(dict(status=value['status'],records=len(value['records']),new_fits=0)))
