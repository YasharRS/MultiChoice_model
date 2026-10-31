"""Propose actual six-parameter circuits from measured controls and human CV.

The surrogate only proposes experiments. Its predictions are never model fit
results. Nine new points exhaust the existing 24-point phase, with three old
circuits repeated as controls in the same twelve-setting native control plan.
"""
from pathlib import Path
import argparse, json, os, sys, warnings
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.extended_plan import PARAMETER_ORDER,BOUNDS
from decision.extended import ExtendedCircuit


def unit(circuit):
    c=ExtendedCircuit.from_dict(circuit)
    x=(np.array([getattr(c,k) for k in PARAMETER_ORDER])-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])
    if not np.isfinite(x).all() or np.any((x<0)|(x>1)):raise ValueError('Circuit outside registered six-parameter domain')
    return x


def phase_points(round_id,task):
    points={};bindings=[]
    for p in sorted((ROOT/'dist/kaggle_parallel_vision').glob(round_id+'-*/jobs_manifest.json')):
        manifest=read(p);state_path=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        if not state_path.exists():continue
        state=read(state_path)
        for job in manifest['jobs']:
            saved=state.get('jobs',{}).get(job['job'],{})
            if job.get('round_id')!=round_id or job.get('tasks')!=[task] or saved.get('version_number') is None:continue
            if saved.get('ref')!=job['kernel_slug'] or saved.get('status') not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):
                raise ValueError('Do not propose while a related submitted experiment is unresolved')
            bindings.append(dict(path=str(p.resolve()),sha256=sha(p),ref=saved['ref'],version=saved['version_number']))
            for c in job.get('native_plan',{}).get('candidates',[]):
                if 'circuit' in c:
                    point=unit(c['circuit']);points[fingerprint(point.tolist())]=point
    return list(points.values()),bindings


def measured_history(control_review,control_bank,profile_path):
    review,bank,profile=map(read,(control_review,control_bank,profile_path))
    if (review['schema']!='intrinsic_control_constraint_review_v1' or review['bank_sha256']!=sha(control_bank)
            or bank['schema']!='verified_intrinsic_control_dominance_bank_v1' or bank['status']!='verified'
            or sha(bank['native_source_proof'])!=bank['native_source_proof_sha256']
            or profile['schema']!='profiled_intrinsic_R3_predictive_fit_v1' or profile['status']!='complete'):
        raise ValueError('Preserved native controls and completed converged predictive human CV required')
    raw=read(bank['native_source_proof'])
    if (raw.get('schema')!='robust_wang_verified_bank_v1' or raw.get('status')!='verified'
            or len(bank['jobs'])!=1 or len(raw['jobs'])!=1 or raw['jobs'][0]['native_trials']!=480):
        raise ValueError('Complete independently verified480-path native constraints required')
    entry=bank['jobs'][0]
    if entry['task']!=profile['task'] or review['task']!=profile['task'] or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
        raise ValueError('Task or actual control outcomes changed')
    controls={}
    rows=read_endpoints(entry['endpoint_path'])
    for record in review['records']:
        c=record['setting'];point=unit(c['circuit']);actual=[r for r in rows if r['setting']['physical_candidate_id']==record['id']]
        if not actual or any(r['setting']['circuit']!=c['circuit'] for r in actual):raise ValueError('Control values do not match actual native measurements')
        eligible=any(entry['threshold_eligibility'][record['id']+'-'+v['id']][str(float(v['threshold_hz']))] for v in bank['registered_views'])
        if eligible!=bool(record['eligible_gates']):raise ValueError('Measured constraint label changed')
        controls[fingerprint(point.tolist())]=(point,bool(eligible))
    human=[];sensory=None
    for name,model in profile['models'].items():
        cv=read(model['source_cv']['path'])
        if sha(model['source_cv']['path'])!=model['source_cv']['sha256']:raise ValueError('Human CV source changed')
        matched=[c for c in cv['cases'] if c['setting']['id']==model['setting']['id'] and c['confidence']==model['confidence']]
        if len(matched)!=1 or matched[0]['status']!='converged' or matched[0]['aggregate']!=model['aggregate']:
            raise ValueError('Only actual converged human validation losses can train the proposal surrogate')
        setting=model['setting'];current={k:setting[k] for k in ('evidence_case','mapping_sha256','gain','contrast','window_ms')}
        if sensory is not None and sensory!=current:raise ValueError('Intrinsic optimization must keep sensory input fixed')
        sensory=current;point=unit(setting['circuit'])
        native_bank=read(profile_path.parent.parent/'dominance_bank/comparison.json')
        if sha(profile_path.parent.parent/'dominance_bank/comparison.json')!=profile['source_bank_sha256']:
            raise ValueError('Human losses are not bound to the preserved actual native R3 bank')
        native=native_bank['jobs'][0]
        if not native['threshold_eligibility'][setting['id']][str(float(model['threshold_hz']))]:raise ValueError('Human model failed its measured controls')
        controls[fingerprint(point.tolist())]=(point,True)
        human.append(dict(model=name,unit_point=point.tolist(),circuit=setting['circuit'],loss=float(model['aggregate']['total']),
                          source_cv=model['source_cv']))
    if len(human)!=2 or len({h['loss'] for h in human})<2:raise ValueError('Two distinct measured predictive objective values required')
    return controls,human,sensory


def propose_points(controls,human,previous,count=9):
    from scipy.stats import qmc,norm
    from sklearn.gaussian_process import GaussianProcessClassifier,GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern,ConstantKernel
    if count!=9 or len(previous)+count>24:raise ValueError('Preserve the existing24-point phase cap; nine new circuits only')
    cx=np.array([x for x,y in controls.values()]);cy=np.array([y for x,y in controls.values()],int)
    if len(set(cy))!=2:raise ValueError('Measured feasible and failed native constraints required')
    hx=np.array([h['unit_point'] for h in human]);hy=np.array([h['loss'] for h in human])
    # With only two human-CV points, kernel hyperparameters cannot be identified.
    # Fix them; disclose weak evidence rather than claiming a well-trained GP.
    with warnings.catch_warnings(record=True) as caught:
        feasible=GaussianProcessClassifier(kernel=ConstantKernel(1.,constant_value_bounds='fixed')*Matern(.35,length_scale_bounds='fixed',nu=2.5),optimizer=None,random_state=0).fit(cx,cy)
        objective=GaussianProcessRegressor(kernel=ConstantKernel(1.,constant_value_bounds='fixed')*Matern(.4,length_scale_bounds='fixed',nu=2.5),alpha=.05,optimizer=None,normalize_y=True,random_state=0).fit(hx,hy)
    pool=qmc.Sobol(6,scramble=True,seed=7301).random_base2(12)
    # Add deterministic neighborhoods of both measured full-circuit models.
    # Reflect at bounds instead of clipping, which would collapse hundreds of
    # proposals to the already sampled NMDA boundary and hide that dimension.
    neighborhoods=[1.-np.abs(1.-np.mod(x+(qmc.Sobol(6,scramble=True,seed=7400+i).random_base2(10)-.5)*.4,2.)) for i,x in enumerate(hx)]
    pool=np.vstack([pool,*neighborhoods])
    mean,sd=objective.predict(pool,return_std=True);sd=np.maximum(sd,1e-12)
    delta=hy.min()-mean-.001;z=delta/sd;ei=delta*norm.cdf(z)+sd*norm.pdf(z)
    pf=feasible.predict_proba(pool)[:,list(feasible.classes_).index(1)]
    score=ei*pf;distance=np.min(np.linalg.norm(pool[:,None]-np.asarray(previous)[None],axis=2),axis=1)
    score[distance<.04]=-np.inf;selected=[]
    for i in range(count):
        index=int(np.argmax(score))
        if not np.isfinite(score[index]):raise ValueError('No distinct next proposal available')
        x=pool[index];values=BOUNDS[:,0]+x*(BOUNDS[:,1]-BOUNDS[:,0]);c=ExtendedCircuit(**dict(zip(PARAMETER_ORDER,values)))
        selected.append(dict(id=f'adaptive-{i:02d}',circuit=c.to_dict(),unit_point=x.tolist(),
            proposal='expected_improvement_times_native_control_feasibility_with_batch_distance_penalty',
            surrogate_mean=float(mean[index]),surrogate_sd=float(sd[index]),predicted_feasibility=float(pf[index]),acquisition=float(score[index])))
        separation=np.linalg.norm(pool-x,axis=1)
        score*=1.-np.exp(-.5*(separation/.15)**2);score[separation<.08]=-np.inf
    return selected,[str(w.message) for w in caught]


def prepare(round_id,task,control_review,control_bank,profile_path,output):
    output=Path(output).resolve();profile_path=Path(profile_path).resolve()
    if output.exists():raise FileExistsError('Never overwrite proposals or submitted experiment identities')
    controls,human,sensory=measured_history(Path(control_review),Path(control_bank),profile_path)
    if read(profile_path)['task']!=task:raise ValueError('Requested and measured human task differ')
    previous,ledger=phase_points(round_id,task)
    proposed,warnings_=propose_points(controls,human,previous)
    alternatives=[h for h in human if ExtendedCircuit.from_dict(h['circuit'])!=ExtendedCircuit()]
    if len(alternatives)!=1:raise ValueError('Exactly one actually measured changed circuit required')
    references=[dict(id='repeat-original',circuit=ExtendedCircuit().to_dict()),
                dict(id='repeat-qualified',circuit=alternatives[0]['circuit']),
                dict(id='repeat-memory',circuit=ExtendedCircuit(tau_nmda_ms=75. if task=='3class' else 150.).to_dict())]
    points=references+proposed
    if len({fingerprint(unit(c['circuit']).tolist()) for c in points})!=12:raise ValueError('Twelve distinct control circuits required')
    result=dict(schema='constrained_wang_controls_v1',round_id=round_id,task=task,
        candidates=[dict(c,**sensory) for c in points],parameter_order=list(PARAMETER_ORDER),bounds=BOUNDS.tolist(),
        previous_submitted_unique_points=len(previous),new_unique_points=9,total_phase_unique_points=len(previous)+9,
        phase_ledger=ledger,source_control_review=dict(path=str(Path(control_review).resolve()),sha256=sha(control_review)),
        source_control_bank=dict(path=str(Path(control_bank).resolve()),sha256=sha(control_bank)),
        source_human_profile=dict(path=str(profile_path),sha256=sha(profile_path)),measured_human_history=human,
        measured_constraint_points=len(controls),surrogate_warnings=warnings_,
        surrogate_only_for_proposals=True,measured_new_model_loss=None,human_fit_evaluated=False,
        sparse_surrogate_warning='Only two converged R3 human-CV objective locations; fixed kernel and weak acquisition evidence. Native controls and later measured human-stimulus CV are mandatory.',
        sensory_parameters_fitted=False,snn_training=False,neuron_count=2000,no_automatic_submission=True,no_automatic_retry=True)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','task'):p.add_argument('--'+name,required=True)
    for name in ('control-review','control-bank','profile','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.round_id,a.task,a.control_review,a.control_bank,a.profile,a.output)
    print(json.dumps(dict(task=r['task'],new_points=9,total_phase_points=r['total_phase_unique_points'],measured_fit=False)))
