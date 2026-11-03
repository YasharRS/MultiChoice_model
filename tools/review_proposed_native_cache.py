"""Independent arithmetic/ownTRAIN reconstruction for the newly owned cache case."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.fit_proposed_native_cache import inputs
from tools.wang_bo_adaptive_observer_inputs import bind,bound
from tools.observer_replay_roundoff import check_reporting_calibration
from tools.kaggle_parallel_vision import write_json

def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve every cache review attempt')
    value=read(fits/'result.json');reg=bound(value['registration']);plan=bound(value['plan'])
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered cache fitter/reviewer changed')
    protocol,ids,samples,_,native,fold,point,member=inputs(reg);human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==reg['task']];field='source_id' if reg['context'].startswith('source_') else 'subject_id';full=[r for r in human if r[field] in fold['train_ids']];sources={samples[i]['source_id'] for i in ids};train=[r for r in full if r['source_id'] in sources]
    proof=dict(original_ownTRAIN_signature=fold['train_signature'],original_ownTRAIN_rows=len(full),pilot_TRAIN_signature=training_signature(train),pilot_TRAIN_rows=len(train),source_ids=sorted({r['source_id'] for r in train}),held_rows_used_for_fitting=False)
    if (training_signature(full)!=fold['train_signature'] or proof!=plan['TRAIN_proof'] or set(fold['train_ids'])&set(fold['validation_ids'])
            or proof['pilot_TRAIN_signature']!=point['pilot_TRAIN_signature'] or plan['original_physical_member']!=member
            or plan['new_ownership']!=reg['logical_candidate_id']):raise ValueError('Wrong independent ownership/TRAIN reconstruction')
    values=[r for r in native if r['source_id'] in set(proof['source_ids'])];fit=bound(value['TRAIN_result']);checks=[]
    if fit['status']!='TRAIN_calibration_locked':raise ValueError('Invalid cached report cannot receive a valid score')
    for c in fit['calibrations'].values():checks.append(check_reporting_calibration(train,values,int(reg['task'][0]),fold,c))
    if {c['kind'] for c in checks}!={'parametric','histogram'}:raise ValueError('Unequal report family')
    o=fit['v29_objective'];replay=next(c for c in checks if c['kind']=='parametric')['replay']
    if replay['components'] is None or o['original_TRAIN_margins']!=fold['human_human_margins']:raise ValueError('Incomplete cached report or changed original margins')
    for n,v in replay['components'].items():np.testing.assert_allclose(o[n],v,rtol=0,atol=1e-9)
    for n,v in replay['raw'].items():np.testing.assert_allclose(o['raw'][n],v,rtol=0,atol=1e-9)
    result=dict(schema='independent_proposed_native_cache_TRAIN_review_v29',status='verified',fit_result=bind(fits/'result.json'),registration=value['registration'],TRAIN_proof=proof,checks=checks,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,new_GPU_submissions=0,new_Wang_paths=0,extra_independent_repetitions=0,held_outcomes_used=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],new_Wang_paths=0)))
