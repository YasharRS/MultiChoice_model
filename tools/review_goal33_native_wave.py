"""Independently replay one actual ownTRAIN Ax wave; no new fits or held data."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_goal33_native_point import prepare,read,bind,bound,reference_identity,reuse_reference
from tools.review_goal33_native_scores import independent_J,GUARDS
from tools.review_nmda_charge_observers import verify_one
from tools.review_wang_bo_observers import check_calibration
from tools.kaggle_parallel_vision import write_json


def review(handoff_path,output):
    cpu,tick=time.process_time(),time.monotonic();handoff=read(handoff_path)
    if (handoff['status']!='ready_for_Ax_host_tell' or handoff['held_outcomes_used']
            or len(handoff['measurements'])!=6):raise ValueError('One complete actual native wave required')
    if Path(output).exists():raise FileExistsError('Preserve every independent score review')
    registration=handoff['analysis_registration'];reg=bound(registration)
    bank=bound(handoff['native_bank']);bound(handoff['reference_bank'])
    if bank['status']!='verified':raise ValueError('Full independent native verification required')
    records=[];calibrations={}
    for item in handoff['measurements']:
        score=bound(item['result']);task=score['task'];task_k=int(task[0])
        if (score['registration']!=registration or score['native_bank']!=handoff['native_bank']
                or score['reference_bank']!=handoff['reference_bank']
                or score['held_human_outcomes_read'] or score['score_is_surrogate_prediction']
                or not score['actual_native_objective'] or score['source_sha256']!=reg['source_sha256']):
            raise ValueError('Only exact owned actual ownTRAIN measurements may be reviewed')
        d=prepare(registration['path'],handoff['native_bank']['path'],handoff['reference_bank']['path'],task,score['parameter_key'])
        if (score['original_TRAIN_signature']!=d['fold']['train_signature']
                or score['original_TRAIN_margins']!=d['fold']['human_human_margins']
                or score['actual_output_head_sha256']!=d['entry']['candidate']['mapping_sha256']
                or score['unit_point']!=d['entry']['kinetic_point']['unit_point']):
            raise ValueError('Head, physical point or original ownTRAIN context changed')
        deltas={n:float(d['models']['candidate'][n]-d['models']['reference'][n]-1e-12) for n in GUARDS}
        for arm in ('candidate','reference'):
            for n in GUARDS:np.testing.assert_allclose(score['choice_metrics'][arm][n],d['models'][arm][n],rtol=0,atol=1e-12)
        for n in GUARDS:np.testing.assert_allclose(score['choice_guard_deltas'][n],deltas[n],rtol=0,atol=1e-15)
        eligible=d['gate']['controls_eligible']
        if score['native_controls_eligible']!=eligible:raise ValueError('Actual native control status changed')
        record=dict(task=task,trial_index=item['trial_index'],result=item['result'],status=score['status'],
            parameter_key=score['parameter_key'],native_controls_eligible=eligible,choice_deltas=deltas,
            failed_choice_guards=[n for n,v in deltas.items() if v>0],J=None,
            ownTRAIN_images=len({r['index'] for r in d['rows']}),human_TRAIN_rows=len(d['train']))
        if not eligible:
            if (score['status']!='native_control_infeasible' or score['objective'] is not None
                    or score['observer_fits_started']):raise ValueError('Failed control received a fabricated J or observer rescue')
        else:
            feasible=all(v<=0 for v in deltas.values())
            if score['status'] not in ('valid','measured_infeasible'):
                raise ValueError('Numerical failure must be independently reviewed rather than scored as valid')
            if (score['status']=='valid')!=feasible:raise ValueError('Native choice failure was hidden by calibration')
            identity=reference_identity(d,task,registration['path'])
            reused,binding=reuse_reference(Path(score['reference_observer_cache']['path']).parent,identity)
            if reused['result']!=score['reference_calibration'] or binding!=score['reference_observer_cache']:
                raise ValueError('Matching reference calibration identity changed')
            values={};raws={}
            for arm,native in (('reference',d['reference']),('candidate',d['rows'])):
                spec=score[arm+'_calibration'];saved=bound(spec);folder=Path(spec['path']).parent
                if spec['sha256'] not in calibrations:
                    certificate=read(folder/'independent_replay.json')
                    if certificate['result']!=spec or saved['status']!='TRAIN_calibration_locked':
                        raise ValueError('No byte-exact independent calibration certificate')
                    if task=='3class':raw=verify_one(folder,spec,d['train'],native,d['fold'],3)['families']['M1']['raw']
                    else:raw=check_calibration(d['train'],native,4,d['fold'],saved['calibrations']['parametric'])['replay']['raw']
                    value=independent_J(raw,d['fold']['human_human_margins'])
                    for n,x in value.items():np.testing.assert_allclose(x,certificate['objective'][n],rtol=0,atol=1e-9)
                    calibrations[spec['sha256']]=dict(result=spec,certificate=bind(folder/'independent_replay.json'),raw=raw,objective=value)
                values[arm]=calibrations[spec['sha256']]['objective'];raws[arm]=calibrations[spec['sha256']]['raw']
                expected=score['objective_details'] if arm=='candidate' else score['matched_reference_objective']
                for n,x in values[arm].items():np.testing.assert_allclose(x,expected[n],rtol=0,atol=1e-9)
            np.testing.assert_allclose(values['candidate']['total'],score['objective'],rtol=0,atol=1e-9)
            record.update(J=values['candidate']['total'],reference_J=values['reference']['total'],raw=raws,
                components=values,relative_J_improvement=(values['reference']['total']-values['candidate']['total'])/values['reference']['total'])
        records.append(record)
    result=dict(schema='independently_replayed_goal33_native_wave_v1',status='verified',handoff=bind(handoff_path),
        records=records,calibrations=list(calibrations.values()),held_human_outcomes_read=False,
        new_fits=0,new_native_paths=0,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,review_source=bind(__file__),human_fit_accepted=False,goal_complete=False)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handoff',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();v=review(a.handoff,a.output)
    print(json.dumps(dict(status=v['status'],records=len(v['records']),new_fits=0)))
