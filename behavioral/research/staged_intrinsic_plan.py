"""Small actual Wang recurrence/NMDA integration block, with frozen inputs.

Two sources per original source-fold and class are chosen by fixed hashes. No
behavioral outcome enters source selection. All five noises remain grouped.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.pilot.protocol import contrast
from behavioral.research.case_locked_readout import validate_policy
from decision.extended import ExtendedCircuit

STAGE='robust_staged_intrinsic'
NATIVE_SEED=2026110102
PARAMETERS=('w_plus','tau_nmda_ms')
POINTS=(('reference',1.6,100.),('wp155',1.55,100.),('tau80',1.6,80.),
        ('tau140',1.6,140.),('wp155-tau140',1.55,140.))


def candidates(baseline):
    if baseline['circuit']!=ExtendedCircuit().to_dict():raise ValueError('Original full Wang anchor required')
    result=[]
    for name,wp,tau in POINTS:
        c=deepcopy(baseline);c['id']='staged-'+name
        c['circuit']=ExtendedCircuit(w_plus=wp,tau_nmda_ms=tau).to_dict();result.append(c)
    return result


def choose_sources(capsule,source_folds):
    by_source={r['source_id'] for r in capsule.samples['test_noisy']}
    if set(source_folds)!=by_source:raise ValueError('Exact complete original source-fold map required')
    if any(type(f) is not int or f not in range(5) for f in source_folds.values()):raise ValueError('Original fivefold integer memberships required')
    chosen=[]
    for label,name in enumerate(capsule.classes):
        for fold in range(5):
            members=[s for s in by_source if source_folds[s]==fold and s.split('/',1)[0]==name]
            if len(members)<2:raise ValueError('Need two independent sources in every class/fold')
            members.sort(key=lambda s:hashlib.sha256(('seed0|native-timescale|'+s).encode()).hexdigest())
            chosen.extend(members[:2])
    if len(chosen)!=10*len(capsule.classes):raise ValueError('Wrong balanced source count')
    return chosen


def make_plan(capsule,task,baseline,source_folds,*,neural_seed=NATIVE_SEED):
    k=int(task[0]);points=candidates(baseline)
    if task not in ('3class','4class') or k!=len(capsule.classes) or neural_seed!=NATIVE_SEED:
        raise ValueError('Explicit task and fresh stage seed required')
    name=baseline['evidence_case']
    if baseline['mapping_sha256']!=capsule.cases[name]['mapping_sha256']:
        raise ValueError('Frozen mapping changed')
    sources=choose_sources(capsule,source_folds);selected=set(sources);items=[]
    for index,row in enumerate(capsule.samples['test_noisy']):
        if row['source_id'] not in selected:continue
        if capsule.classes[row['label']]!=row['source_id'].split('/',1)[0]:raise ValueError('Image label/source mismatch')
        item=dict(split='test_noisy',index=index,source_id=row['source_id'],label=row['label'],
                  noise_level=row['noise_level'],repeat=0,source_fold=source_folds[row['source_id']])
        e=contrast(capsule.evidence(name,item)[None],baseline['contrast'])
        gain=capsule.gain_hz(name,baseline['gain'])
        if not np.isfinite(e).all() or np.any(e<0) or not np.isfinite(gain) or gain<=0 or e.max()*gain*.0001>1:
            raise ValueError('Sensory rate outside actual native source domain')
        items.append(item)
    expected={(s,n) for s in sources for n in (.68,.74,.8,.86,.92)}
    if len(items)!=len(expected) or {(r['source_id'],r['noise_level']) for r in items}!=expected:
        raise ValueError('All noisy versions of every source must stay aligned')
    items.sort(key=lambda r:hashlib.sha256(('seed0|staged-native-order|'+r['source_id']+'|'+format(r['noise_level'],'.12g')).encode()).hexdigest())
    batches=[]
    for setting in points:
        def add(values,phase):batches.append(dict(index=len(batches),items=values,setting=deepcopy(setting),phase=phase))
        add([dict(control='background',source_id='control/background',label=-1,noise_level=0.,repeat=s) for s in range(20)],'background_control')
        add([dict(control='equal' if s%(k+1)==0 else 'preferred',preferred=s%(k+1)-1,
                  source_id=f'control/{s%(k+1)-1}',label=-1,noise_level=0.,repeat=s//(k+1)) for s in range(20)],'rotating_control')
        for start in range(0,len(items),20):
            values=[dict(item,expected_slot=slot) for slot,item in enumerate(items[start:start+20])]
            add(values+[None]*(20-len(values)),'staged_intrinsic_evaluation')
    result=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=neural_seed,
        batch_size=20,batches=batches,candidates=points,sources=sources,sources_per_class=10,
        source_folds={s:source_folds[s] for s in sources},parameter_order=list(PARAMETERS),
        human_outcomes_included=False,sensory_kind='prepared_evidence_capsule',independent_final_test=False,
        coverage=dict(scope='counterbalanced_source_fold_native_R1_screen',source_images=10*k,noisy_images=50*k,
            candidates=5,native_data_paths=250*k,native_control_paths=200,native_repeats_per_image_per_candidate=1,
            full_presented_stimulus_coverage=False,final_R10_confirmation=False),
        fixed_input=dict(gain=baseline['gain'],contrast=baseline['contrast'],window_ms=baseline['window_ms'],
                         mapping_sha256=baseline['mapping_sha256']),
        native_random_policy='Fresh native seed; identical image-slot order pairs all candidates. Different images reuse slot streams; conditions and readout views are not independent neural repeats.',
        selection_scope='Sources use original fixed CV membership and source hashes, never behavioral outcomes. Human/candidate fitting is local after independent neural verification.',
        goal_complete=False)
    result['plan_sha256']=fingerprint(result);return result


def reconstruct_plan(job,capsule):
    if job.get('staged_intrinsic') is not True or job.get('recurrent_fitting') is not True or job.get('snn_training') is not False:
        raise ValueError('Explicit actual circuit optimization with frozen SNN required')
    if job.get('varied_intrinsic_dimensions')!=list(PARAMETERS):raise ValueError('Only the registered two intrinsic dimensions vary')
    validate_policy(job['decision_readout'])
    result=make_plan(capsule,job['tasks'][0],job['staged_baseline_setting'],job['source_fold_map'],neural_seed=job['native_seed'])
    if result!=job['native_plan']:raise ValueError('Point, source, window or slot plan changed')
    return result


def runtime_parameter_snapshot(network,arguments,parameters):
    """Capture actual arrays handed to Brian, not only the intended JSON values."""
    import brian2 as br
    cfg=network.config;ne=cfg.batch_size*cfg.n_e;ni=cfg.batch_size*cfg.n_i
    fields={'w_plus':(network.E.fit_wp,1.,ne,parameters.w_plus*parameters.selective_recurrence_scale),
        'w_minus':(network.E.fit_wm,1.,ne,parameters.w_minus*parameters.selective_recurrence_scale),
        'tau_nmda_ms':(network.E.fit_tau_nmda,br.ms,ne,parameters.tau_nmda_ms),
        'inhibition_e':(network.E.fit_inhibition,1.,ne,parameters.inhibition_scale),
        'inhibition_i':(network.I.fit_inhibition,1.,ni,parameters.inhibition_scale),
        'excitatory_tau_ms':(network.E.tau,br.ms,ne,parameters.excitatory_tau_ms)}
    result={}
    for name,(key,unit,size,value) in fields.items():
        variable=getattr(key,'variable',None)
        matches=[v for view,v in arguments.items() if variable is not None and getattr(view,'variable',None) is variable]
        if len(matches)!=1:raise ValueError('Missing or duplicate actual standalone variable: '+name)
        # Brian VariableView equality is array-valued. Re-accessing E.fit_wp
        # and looking it up as a dictionary key can trigger ambiguous truth.
        a=np.asarray(matches[0]/unit)
        if a.shape!=(size,) or a.dtype!=np.float64 or not np.isfinite(a).all() or not np.allclose(a,value,rtol=0,atol=1e-12):
            raise ValueError('Wrong actual standalone parameter vector: '+name)
        result[name]=a.copy()
    return result


def runtime_overlay(intrinsic,connector):
    """Stage/seed/readout dispatch, actual-parameter logging and forecasting only."""
    prior="('robust_full_repeated','robust_subset_repeated','robust_locked_full_pilot')"
    revised=prior[:-1]+",'"+STAGE+"')"
    seed="if plan['stage'] in "+prior+":"
    if intrinsic.count(seed)!=1 or connector.count(prior)!=2:raise ValueError('Unexpected immutable executor')
    a=intrinsic.replace(seed,"if plan['stage'] in "+revised+":")
    anchor="    full=job['native_plan']['stage'] in "+prior
    extra="    if job['native_plan']['stage']=='"+STAGE+"':\n        if job.get('varied_intrinsic_dimensions')!=['w_plus','tau_nmda_ms'] or job.get('recurrent_fitting') is not True:raise ValueError('Wrong staged intrinsic parameter scope')\n        optimized=['w_plus','tau_nmda_ms']\n"
    if a.count(anchor)!=1:raise ValueError('Unexpected parameter reporting guard')
    a=a.replace(anchor,extra+anchor)
    cap="task=f\"{cfg.n_choices}class\";capsule=EvidenceCapsule(source,spec['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])"
    check=cap+"\n            if job['native_plan']['stage']=='"+STAGE+"':\n                from .staged_intrinsic_plan import reconstruct_plan\n                reconstruct_plan(job,capsule)"
    if a.count(cap)!=1:raise ValueError('Unexpected capsule validation')
    a=a.replace(cap,check)
    b=connector.replace(prior,revised)
    at='times.append(time.monotonic()-tick)'
    if b.count(at)!=1:raise ValueError('Unexpected batch timing checkpoint')
    forecast=at+"\n            if plan['stage']=='"+STAGE+"' and batch['phase']=='staged_intrinsic_evaluation' and len(times)==3:\n                predicted=(len(plan['batches'])-len(times))*times[-1]*1.25\n                result['first_image_remaining_forecast_seconds']=predicted\n                if predicted>payload['work_deadline']-time.monotonic():raise TimeoutError('Measured staged cost exceeds retained budget')"
    b=b.replace(at,forecast)
    call="br.device.run(run_args=network.run_args(RateSchedule(schedule),parameters),results_directory='current_results',with_output=False)"
    logged="arguments=network.run_args(RateSchedule(schedule),parameters)\n            if plan['stage']=='"+STAGE+"':\n                from .staged_intrinsic_plan import runtime_parameter_snapshot\n                parameter_dir=root/'parameter_vectors';parameter_dir.mkdir(exist_ok=True)\n                np.savez_compressed(parameter_dir/f\"batch_{batch['index']:04d}.npz\",**runtime_parameter_snapshot(network,arguments,parameters))\n            br.device.run(run_args=arguments,results_directory='current_results',with_output=False)"
    if b.count(call)!=1:raise ValueError('Unexpected native run-argument dispatch')
    b=b.replace(call,logged)
    if a.replace(check,cap).replace(extra+anchor,anchor).replace("if plan['stage'] in "+revised+":",seed)!=intrinsic:
        raise ValueError('Executor adaptation escaped declared scope')
    if b.replace(logged,call).replace(forecast,at).replace(revised,prior)!=connector:raise ValueError('Evaluator adaptation escaped declared scope')
    compile(a,'staged_intrinsic_executor','exec');compile(b,'staged_connector_executor','exec')
    return a,b
