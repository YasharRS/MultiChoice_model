"""Own-TRAIN, full-coverage Goal32 objective; native paths are never synthesized.

The first block deliberately owns source_0 only. Other original outer folds
require their own registered connector, masks and cache identity before fitting.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research.joint_intrinsic_domain import circuit, key
from behavioral.research.joint_intrinsic_image_plan import DATA_PHASE, HEADS
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.population_gain_fit import GUARDS, metrics

SCHEMA = 'goal32_native_objective_registration_v1'
BANK_SCHEMA = 'verified_six_intrinsic_full_noisy_R1_v30'
NATIVE_SEED = 2026110201
INPUTS = {
    '3class': dict(gain=16., contrast=.25, window_ms=1000., evidence_case='source_0'),
    '4class': dict(gain=8., contrast=1., window_ms=1000., evidence_case='causal-kernel'),
}
NATIVE_SOURCES = (
    'tools/collect_joint_intrinsic_images.py','tools/joint_intrinsic_source.py',
    'tools/windows_artifact_inventory.py','tools/collect_kaggle_wang_results.py',
    'tools/collect_connected_wang_results.py','tools/review_synaptic_precision_readback.py',
    'behavioral/research/joint_intrinsic_domain.py','behavioral/research/joint_intrinsic_image_plan.py',
    'behavioral/research/joint_intrinsic_image_gpu.py','behavioral/research/joint_intrinsic_image_validation.py',
    'behavioral/research/current_noisy_r10.py','behavioral/research/wang_bo_plan.py',
    'behavioral/research/locked_full_pilot.py','behavioral/research/repeated_subset_plan.py',
    'behavioral/research/case_parallel_gpu.py','behavioral/research/human_bridge_gpu.py',
    'behavioral/research/dual_gpu.py','behavioral/research/connector_gpu.py',
    'behavioral/research/case_locked_readout.py','behavioral/research/control_eligibility.py',
    'behavioral/research/locked_readout.py','behavioral/research/dominance_readout.py',
    'behavioral/research/gated_sustained_readout.py','behavioral/pilot/common.py','behavioral/pilot/gpu.py',
    'bridge/synaptic_image_capsule.py','bridge/nmda_charge_capsule.py',
    'bridge/incumbent_wang_capsule.py','bridge/human_bridge_capsule.py',
    'bridge/frozen_case_capsule.py','bridge/native_aware_capsule.py',
    'bridge/wang_bo_capsule_v2.py','bridge/data.py','bridge/runner.py',
    'decision/config.py','decision/inputs.py','decision/model.py','decision/tunable.py',
    'decision/extended.py','decision/nmda_charge.py','decision/nmda_conductance_graph.py',
    'decision/synaptic_precision.py','decision/synaptic_precision_graph.py',
    'decision/protected_kinetic_validation.py','decision/synaptic_precision_validation.py','decision/extended_validation.py',
    'decision/standalone_argument_readback.py','decision/standalone_arguments.py',
    'decision/readout.py','decision/validation.py','decision/runner.py',
)
POLICIES = {task: dict(rule='gated_sustained_same_winner', threshold_hz=20.,
    margin_hz=0., dwell_ms=50., gate_fraction=.25 if task=='3class' else 0.)
    for task in INPUTS}
REQUIRED_SOURCES = (
    'behavioral/research/goal32_native_objective.py','tools/score_goal32_native_point.py',
    'behavioral/research/joint_intrinsic_domain.py','behavioral/research/joint_intrinsic_image_plan.py',
    'behavioral/research/case_locked_readout.py','behavioral/research/population_gain_fit.py',
    'behavioral/research/pooled_protocol.py','behavioral/research/pooled_observation.py',
    'behavioral/pilot/observation.py','behavioral/research/nmda_charge_reporting.py',
    'behavioral/research/mean_confidence_transfer.py','behavioral/research/wang_bo_observation.py',
    'tools/review_nmda_charge_observers.py','tools/review_mean_confidence_transfer.py',
    'tools/review_wang_bo_observers.py','tools/review_locked_pooled_means.py',
    'tools/review_human_bridge_observers.py','tools/summarize_pooled_human_fit.py',
    'tools/cpu_fit_slots.py',
)
REQUIRED_SOURCES = tuple(dict.fromkeys((*REQUIRED_SOURCES,*NATIVE_SOURCES)))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Registered input changed')
    return read(spec['path'])


def own_rows(path, task, fold):
    """Reject/skip held rows from identity metadata before parsing any outcome."""
    allowed=set(fold['train_ids']); result=[]
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for raw in csv.DictReader(stream):
            if raw['task'] != task or raw['source_id'] not in allowed:
                continue
            row=dict(raw)
            for name in ('decision_time_s','reaction_time_s','confidence_0_100','noise_level'):
                row[name]=float(row[name]) if row[name] else float('nan')
            for name in ('true_label_vision','choice_vision'):
                row[name]=int(row[name]) if row[name] else -1
            for name in ('valid_choice','valid_DT','valid_RT','valid_C'):
                if row[name] not in ('True','False'):
                    raise ValueError('Original explicit endpoint masks required')
                row[name]=row[name]=='True'
            result.append(row)
    if len(result)!=fold['train_rows'] or training_signature(result)!=fold['train_signature']:
        raise ValueError('Original ownTRAIN signature/count differs')
    if len({row['subject_id'] for row in result})!=20:
        raise ValueError('All20 original people must remain in this source-owned fit')
    return result


def joint_from_raw(raw, margins):
    """Registered J; never reuse legacy JSD-only or quantile objective totals."""
    fields={'choice_jsd':'choice_jsd','accuracy_mae':'accuracy','DT_mean_mae_s':'DT',
            'RT_mean_mae_s':'RT','C_mean_mae':'C'}
    if any(name not in margins or not np.isfinite(margins[name]) or margins[name]<=0
           for name in fields.values()):
        raise ValueError('All original positive human-human margins required')
    if any(raw.get(name) is None or not np.isfinite(raw[name]) or raw[name]<0 for name in fields):
        return dict(status='invalid_incomplete_endpoints', total=None)
    scaled={name:float(raw[name]/margins[target]) for name,target in fields.items()}
    choice=.5*(scaled['choice_jsd']+scaled['accuracy_mae'])
    timing=.5*(scaled['DT_mean_mae_s']+scaled['RT_mean_mae_s'])
    confidence=scaled['C_mean_mae']
    return dict(status='valid_complete_means', total=float((choice+timing+confidence)/3),
                choice_component=choice,time_component=timing,confidence_component=confidence,
                raw={name:float(raw[name]) for name in fields},original_TRAIN_margins=dict(margins))


def choice_gate(candidate, reference, controls):
    if set(candidate)!=set(GUARDS) or set(reference)!=set(GUARDS):
        raise ValueError('Every original separate choice guard is required')
    if not all(np.isfinite(x) for m in (candidate,reference) for x in m.values()):
        raise ValueError('Non-finite choice metrics are not valid objective values')
    checks={name:bool(candidate[name]<=reference[name]+1e-12) for name in GUARDS}
    return dict(guards=checks, controls_eligible=bool(controls),
                eligible=bool(controls and all(checks.values())))


def native_provenance(bank, entry, task, parameter_key, objective_registration=None):
    """Follow the independent collector certificate to its registered native run.

    A schema/status label cannot establish a new measurement. The immutable
    design owns the actual job, source contract and current objective; the
    terminal state and preserved inventory independently own its exact-v1 files.
    No raw human data or held target is loaded by this provenance check.
    """
    import zipfile
    manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state'])
    design=bound(bank['design']);registration=design['bindings']['objective_registration']
    reg=bound(registration)
    if (objective_registration is not None and registration!=objective_registration
            or reg.get('schema')!=SCHEMA or manifest.get('native_measurement_design')!=bank['design']
            or not manifest.get('run_id') or manifest['run_id']!=terminal.get('run_id')
            or manifest['run_id']!=design.get('run_id')):
        raise ValueError('Native bank is not owned by this fresh objective registration/run')
    expected={name:reg['source_sha256'][name] for name in NATIVE_SOURCES}
    root=Path(__file__).resolve().parents[2]
    if (bank.get('collector_source_sha256')!=expected
            or any(sha(root/name)!=digest for name,digest in expected.items())
            or any(design.get('source_sha256',{}).get(name)!=digest for name,digest in expected.items()
                   if name in design.get('source_sha256',{}))):
        raise ValueError('Native collector/executor/physics source contract changed')
    jobs={j['job']:j for j in manifest['jobs']};proofs={j['job']:j for j in bank['jobs']}
    if (len(jobs)!=len(manifest['jobs']) or len(proofs)!=len(bank['jobs'])
            or set(jobs)!=set(proofs) or set(jobs)!=set(design['jobs'])
            or entry.get('job') not in jobs):
        raise ValueError('Native entry has no unique registered independently verified job owner')
    name=entry['job'];job=jobs[name];proof=proofs[name];saved=terminal['jobs'][name]
    point=entry['kinetic_point'];plan=job['native_plan']
    if (proof.get('status')!='verified' or saved['status']!='COMPLETE'
            or saved['version_number']!=1 or saved['ref']!=job['kernel_slug']
            or job.get('expected_version_number')!=1 or job['tasks']!=[task]
            or job.get('current_goal32_six_intrinsic') is not True
            or job.get('objective_registration_sha256')!=registration['sha256']
            or job['joint_intrinsic_design']!=design['jobs'][name]
            or job['joint_intrinsic_design']['parameter_key']!=parameter_key
            or job['joint_intrinsic_design']['unit_point']!=point['unit_point']
            or plan['point']!=point or plan['candidates']!=[entry['candidate']]
            or plan['coverage']['native_data_paths']!=entry['native_paths']):
        raise ValueError('Native point/job/terminal/design ownership differs')
    inventory_spec=proof['inventory'];inventory=bound(inventory_spec)
    inventory_path=Path(bank['terminal_state']['path']).parent/'artifact_inventory'/(name+'.json')
    if (Path(inventory_spec['path']).resolve()!=inventory_path.resolve()
            or inventory.get('schema')!='vision_artifact_inventory_v1'
            or inventory.get('backup_complete') is not True
            or any(inventory.get(field)!=value for field,value in (
                ('job',name),('account',job['account']),('ref',job['kernel_slug']),('version_number',1)))
            or not inventory.get('files')
            or any(f.get('backup_status') not in ('downloaded','verified') for f in inventory['files'])
            or proof['published_files']!=len(inventory['files'])):
        raise ValueError('Independent certificate is not the preserved exact-version inventory')
    if sha(job['bundle_path'])!=job['bundle_sha256']:
        raise ValueError('Verified native source bundle changed')
    with zipfile.ZipFile(job['bundle_path']) as source:
        contents=json.loads(source.read('source_manifest.json'))['files']
        for filename,digest in expected.items():
            if filename.startswith(('behavioral/','bridge/','decision/')):
                if (contents.get(filename)!=digest
                        or hashlib.sha256(source.read(filename)).hexdigest()!=digest):
                    raise ValueError('Registered native source differs from actual submitted bundle: '+filename)
    return dict(status='verified_transitive_registered_native_bank',run_id=manifest['run_id'],job=name,
        jobs_manifest=bank['jobs_manifest'],terminal_state=bank['terminal_state'],design=bank['design'],
        objective_registration=registration,inventory=inventory_spec,
        source_bundle=dict(path=job['bundle_path'],sha256=job['bundle_sha256']))


def load_native_entry(bank_path, task, parameter_key, stimuli, *, objective_registration=None):
    bank=read(bank_path); n=180*int(task[0])
    if (bank.get('schema')!=BANK_SCHEMA or bank.get('status')!='verified'
            or not bank.get('jobs') or any(j.get('status')!='verified' for j in bank['jobs'])):
        raise ValueError('Complete independently verified full native bank required')
    matching=[e for e in bank['candidates'] if e['task']==task
              and e['kinetic_point']['parameter_key']==parameter_key]
    if len(matching)!=1:
        raise ValueError('Exactly one owned native point required')
    entry=matching[0]; point=entry['kinetic_point'];setting=entry['candidate']
    native_provenance(bank,entry,task,parameter_key,objective_registration)
    if (entry['context']!='source_0' or entry['native_paths']!=n
            or entry['native_repeats_per_image']!=1 or entry['image_indices']!=list(range(n))
            or not entry['full_presented_stimulus_coverage'] or entry['final_R10_confirmation']
            or setting['mapping_sha256']!=HEADS[task]
            or any(setting[name]!=value for name,value in INPUTS[task].items())
            or key(task,'source_0',point['unit_point'])!=parameter_key
            or setting['circuit']!=circuit(point['unit_point']).to_dict()):
        raise ValueError('Protected connector/input or six-dimensional native identity differs')
    endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])
    if bind(endpoint['path'])!=endpoint:
        raise ValueError('Verified native endpoints changed')
    if len(stimuli)!=n or {s['index'] for s in stimuli}!=set(range(n)):
        raise ValueError('Exact full presented stimulus metadata required')
    samples={s['index']:s for s in stimuli}; rows=[];seen=set();physical=set()
    with Path(endpoint['path']).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);i=row['index'];p=row['physical_native_path']
            if i not in samples or i in seen or row['repeat']!=0 or row['phase']!=DATA_PHASE:
                raise ValueError('Foreign/duplicate native input or synthetic repetition')
            sample=samples[i]
            if (row['task']!=task or row['split']!='test_noisy' or row['setting']!=setting
                    or any(row[name]!=sample[name] for name in ('source_id','label','noise_level'))
                    or not 0<=row['slot']<20 or p['slot']!=row['slot']
                    or row['expected_slot']!=row['slot']
                    or row['native_seed']!=NATIVE_SEED or p['seed']!=NATIVE_SEED
                    or p['version']!=1 or p['batch']!=row['batch']):
                raise ValueError('Native model/image/physical slot/seed alignment differs')
            require_row_policy(row,POLICIES[task])
            path=tuple(p[name] for name in ('ref','version','batch','slot','seed'))
            if path in physical:
                raise ValueError('One actual trajectory cannot count twice')
            if row['choice']>=0:
                values=[row['L_s'],row['gap_hz']]
                if (row['choice']>=int(task[0]) or row['tie'] or row['timeout']
                        or any(x is None for x in values) or not np.isfinite(values).all()
                        or min(values)<0):
                    raise ValueError('Unique decisions need actual finite native latency and gap')
            elif row['choice']!=-1 or bool(row['tie'])==bool(row['timeout']):
                raise ValueError('Ties and timeouts remain distinct actual outcomes')
            physical.add(path);seen.add(i);rows.append(row)
    if seen!=set(samples) or len(rows)!=n:
        raise ValueError('Every original noisy image needs one actual native path')
    return bank,entry,rows,endpoint


def registration_inputs(registration, task):
    reg=read(registration)
    if (reg['schema']!=SCHEMA or reg['context']!='source_0'
            or reg['max_fit_processes']!=2 or reg['threads_per_process']!=1
            or reg['choice_guards']!=list(GUARDS) or reg['nonworse_tolerance']!=1e-12
            or reg['confidence_families']!={'3class':'M1','4class':'parametric'}):
        raise ValueError('Preregistered same-task/context objective/observer freedom required')
    root=Path(__file__).resolve().parents[2]
    if not set(REQUIRED_SOURCES).issubset(reg['source_sha256']):
        raise ValueError('Scorer, objective, observer and independent replay sources must be registered')
    for name,digest in reg['source_sha256'].items():
        if sha(root/name)!=digest:
            raise ValueError('Registered scorer/observer/reviewer source changed: '+name)
    protocol=bound(reg['protocol']);prep=bound(reg['stimulus_preparation'])
    if prep['protocol']!=reg['protocol'] or prep['tasks'][task]['first_optimization_context']!='source_0':
        raise ValueError('Original full-noisy alignment/protocol required')
    plan=bound(prep['tasks'][task]['stimulus_plan'])
    fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
    ds=protocol['dataset']
    if sha(ds['trials_path'])!=ds['trials_sha256']:
        raise ValueError('Original human observation bytes changed')
    train=own_rows(ds['trials_path'],task,fold)
    native_sources={s['source_id'] for s in plan['stimuli']}
    if not set(fold['train_ids']).issubset(native_sources):
        raise ValueError('Native bank omits original TRAIN source identities')
    return reg,protocol,fold,train,plan['stimuli']


def prepare(registration, bank_path, reference_bank_path, task, parameter_key):
    reg,protocol,fold,train,stimuli=registration_inputs(registration,task)
    binding=bind(registration)
    bank,entry,allrows,endpoint=load_native_entry(bank_path,task,parameter_key,stimuli,
        objective_registration=binding)
    center_key=key(task,'source_0',[.5]*6)
    refbank,refentry,allref,refendpoint=load_native_entry(reference_bank_path,task,center_key,stimuli,
        objective_registration=binding)
    def streams(rows):
        return {r['index']:tuple(r[n] for n in ('source_id','label','noise_level','slot','repeat','native_seed')) for r in rows}
    if streams(allrows)!=streams(allref):
        raise ValueError('Candidate and reference use different actual paired input streams')
    sources=set(fold['train_ids']);rows=[r for r in allrows if r['source_id'] in sources]
    reference=[r for r in allref if r['source_id'] in sources]
    if len(rows)*20!=len(train) or len(reference)!=len(rows):
        raise ValueError('All20 people and complete original source0 TRAIN images required')
    aligned={(s['source_id'],s['noise_level']):s for s in stimuli}
    if len(aligned)!=len(stimuli):raise ValueError('Stimulus source/noise identities are not unique')
    for row in train:
        sample=aligned.get((row['source_id'],row['noise_level']))
        if sample is None or sample['label']!=row['true_label_vision']:
            raise ValueError('Human/native true class or noise identity differs')
    target=make_target(train,int(task[0]),norms=fold['norms'])
    models={name:metrics(target.matrix,make_native(rr,int(task[0])).matrix,int(task[0]))
            for name,rr in [('candidate',rows),('reference',reference)]}
    gate=choice_gate(models['candidate'],models['reference'],entry['readout_eligible'] and refentry['readout_eligible'])
    return dict(reg=reg,fold=fold,train=train,rows=rows,reference=reference,entry=entry,
        endpoint=endpoint,reference_endpoint=refendpoint,models=models,gate=gate,
        target=target,bank=bank,reference_bank=refbank)


def calibrate_and_verify(train, rows, task, fold, folder, reg, progress=None):
    """Reuse independently checked producer/reviewer pairs, with no held fitting."""
    from tools.cpu_fit_slots import reserve
    from tools.kaggle_parallel_vision import write_json
    root=Path(__file__).resolve().parents[2]
    cpu,tick=time.process_time(),time.monotonic()
    with reserve(root.parent/'work/cpu_fit_slots',timeout=60):
        if task=='3class':
            from behavioral.research.nmda_charge_reporting import calibrate
            from tools.review_nmda_charge_observers import verify_one
            fitted=calibrate(train,rows,3,fold,folder,reg['attempt_watchdogs_seconds'],progress)
            if fitted['status']!='TRAIN_calibration_locked':
                raise ValueError('Invalid primary M1 calibration; failed attempts retained')
            proof=verify_one(folder,bind(folder/'TRAIN_result.json'),train,rows,fold,3)
            raw=proof['families']['M1']['raw']
        else:
            from behavioral.research.wang_bo_observation import calibrate
            from tools.review_wang_bo_observers import check_calibration
            fitted=calibrate(train,rows,4,fold,folder,limits=reg['attempt_watchdogs_seconds'],
                max_nfev=reg['max_nfev'],progress=progress)
            if fitted['status']!='TRAIN_calibration_locked':
                raise ValueError('Invalid primary raw-gap calibration; failed attempts retained')
            proof=check_calibration(train,rows,4,fold,fitted['calibrations']['parametric'])
            raw=proof['replay']['raw']
    objective=joint_from_raw(raw,fold['human_human_margins'])
    if objective['status']!='valid_complete_means':
        raise ValueError('Missing behavioral conditions have no valid complete J')
    saved=fitted['v29_objective']
    for name in ('total','choice_component','time_component','confidence_component'):
        np.testing.assert_allclose(objective[name],saved[name],rtol=0,atol=1e-9)
    result=dict(status='independently_replayed_TRAIN_calibration',result=bind(folder/'TRAIN_result.json'),
        proof=proof,objective=objective,primary_confidence=reg['confidence_families'][task],
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(folder/'independent_replay.json',result)
    return result


def input_diagnostics(evidence, samples, train, k, *, gain_multiplier, contrast,
                      clean_TRAIN_q95, window_ms=1000.):
    """Pure TRAIN input audit; normalized masses are diagnostics, never inputs.

    ``evidence`` is the frozen raw nonnegative head output on all stimuli. Human
    rows must already be filtered by own_rows; this helper does not load files.
    Rates and their time integral are not measured postsynaptic AMPA currents.
    No fit, native simulation, threshold selection or held scoring is performed.
    """
    from scipy.stats import spearmanr
    from behavioral.research.pooled_observation import endpoint_valid,truth
    e=np.asarray(evidence,float)
    if (e.shape!=(len(samples),30,k) or not np.isfinite(e).all() or np.any(e<0)
            or not np.isfinite([gain_multiplier,contrast,clean_TRAIN_q95,window_ms]).all()
            or gain_multiplier<=0 or not 0<contrast<=1 or clean_TRAIN_q95<=0 or window_ms<=0):
        raise ValueError('Aligned raw evidence, fixed TRAIN scale and physical input settings required')
    by_image={};meta={(s['source_id'],float(s['noise_level'])):i for i,s in enumerate(samples)}
    if len(meta)!=len(samples):raise ValueError('Unique source/noise stimuli required')
    for r in train:
        identity=r['source_id'],float(r['noise_level'])
        if identity not in meta or int(samples[meta[identity]]['label'])!=r['true_label_vision']:
            raise ValueError('Human TRAIN image/category mapping differs')
        by_image.setdefault(meta[identity],[]).append(r)
    ids=sorted(by_image)
    if not ids:raise ValueError('No ownTRAIN image targets')
    for i in ids:
        rr=by_image[i]
        if len(rr)!=20 or len({r['subject_id'] for r in rr})!=20:
            raise ValueError('All20 original rows per image must be retained, with endpoint masks')
    e=e[ids];transformed=contrast*e+(1-contrast)*e.mean(2,keepdims=True)
    np.testing.assert_allclose(transformed.sum(2),e.sum(2),rtol=1e-12,atol=1e-12)
    rates=transformed*(40*gain_multiplier/clean_TRAIN_q95)
    if np.any(rates*.0001>1):raise ValueError('Actual .1ms Poisson generator Hz domain exceeded')
    boundaries=np.rint(np.linspace(50,50+window_ms,31)/.1).astype(int)
    lengths=np.diff(boundaries)*.0001
    if np.any(lengths<=0):raise ValueError('Every temporal bin needs a physical integration interval')
    integrated=np.cumsum(rates*lengths[None,:,None],axis=1)
    target=make_target(train,k,norms=dict(choice_jsd=1.,DT=1.,RT=1.,C=1.))
    group_index={g:i for i,g in enumerate(target.groups)}
    groups=[(float(samples[i]['noise_level']),int(samples[i]['label'])) for i in ids]
    raw=[]
    for i in ids:
        original=by_image[i]
        rr=[r for r in original if truth(r.get('source_context_valid',True))]
        valid=[r for r in rr if endpoint_valid(r,'choice')]
        counts=np.bincount([r['choice_vision'] for r in valid],minlength=k).astype(float)
        means={}
        for endpoint,field in [('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')]:
            vv=[r[field] for r in rr if endpoint_valid(r,endpoint)]
            means[endpoint]=float(np.mean(vv)) if vv else None
        raw.append(dict(index=i,source_id=samples[i]['source_id'],label=samples[i]['label'],
            noise_level=samples[i]['noise_level'],human_rows=20,human_valid_context_rows=len(rr),
            human_valid_choice_count=len(valid),
            human_choice_fraction=(counts/counts.sum()).tolist() if counts.sum() else None,human_means=means))
    summaries=[]
    for prefix in (5,10,15,20,25,30):
        v=integrated[:,prefix-1];totals=v.sum(1);p=np.zeros((len(ids),k+2))
        positive=totals>0;p[positive,:k]=v[positive]/totals[positive,None];p[~positive,k+1]=1
        largest=v.max(1);unique=(v==largest[:,None]).sum(1)==1
        hard=np.zeros_like(p)
        hard[np.flatnonzero(positive&unique),v[positive&unique].argmax(1)]=1
        hard[positive&~unique,k]=1;hard[~positive,k+1]=1
        matrices={}
        for label,a in [('normalized_input_mass',p),('hard_input_winner',hard)]:
            m=np.zeros((len(target.groups),k+2))
            for group,at in group_index.items():
                selected=np.array([g==group for g in groups])
                if not selected.any():raise ValueError('TRAIN stimulus support misses a class/noise group')
                m[at]=a[selected].mean(0)
            matrices[label]=metrics(target.matrix,m,k)
        associations={}
        for endpoint in ('DT','RT','C'):
            valid=np.array([r['human_means'][endpoint] is not None for r in raw])
            x=totals[valid];y=np.array([r['human_means'][endpoint] for r in raw if r['human_means'][endpoint] is not None])
            corr=float(spearmanr(x,y).statistic) if len(x)>2 and np.ptp(x)>0 and np.ptp(y)>0 else None
            associations[endpoint]=dict(Spearman_strength_vs_human_mean=corr,images=int(valid.sum()))
        summaries.append(dict(prefix=prefix,zero_evidence_images=int(np.count_nonzero(~positive)),
            positive_tied_images=int(np.count_nonzero(positive&~unique)),diagnostic_choice_metrics=matrices,
            mean_total_integrated_rate=float(totals.mean()),human_mean_associations=associations))
        for position,r in enumerate(raw):
            active=rates[position,:prefix]>0
            first=[float(boundaries[np.flatnonzero(active[:,cls])[0]]*.1)
                   if active[:,cls].any() else None for cls in range(k)]
            strengths=v[position]
            ordered=np.sort(strengths)
            relative_gap=float((ordered[-1]-ordered[-2])/totals[position]) if positive[position] else 0.
            r.setdefault('prefixes',[]).append(dict(prefix=prefix,
                integrated_additional_rate_Hz_seconds=v[position].tolist(),
                normalized_diagnostic_mass=p[position,:k].tolist(),
                zero_evidence=bool(not positive[position]),
                rate_mean_by_class_Hz=(v[position]/lengths[:prefix].sum()).tolist(),
                additional_input_first_nonzero_onset_ms_by_class=first,
                integrated_diagnostic_winner_runnerup_relative_gap=relative_gap,
                integrated_diagnostic_max_min_relative_contrast=float(np.ptp(strengths)/totals[position])
                    if positive[position] else 0.))
    return dict(status='TRAIN_input_diagnostic_no_model_selection',human_TRAIN_rows=len(train),
        images=len(ids),classes=k,physical_bin_lengths_seconds=lengths.tolist(),
        gain_multiplier=gain_multiplier,contrast=contrast,static_clean_visual_TRAIN_q95=clean_TRAIN_q95,
        maximum_additional_rate_Hz=float(rates.max()),zero_input_remains_zero=True,
        mean_preserving_contrast_verified=True,normalized_masses_are_sensory_input=False,
        rate_is_measured_AMPA_current=False,neural_simulations_or_repeats_added=0,
        held_outcomes_used=False,thresholds_or_parameters_selected=False,prefix_summary=summaries,
        per_image=raw,interpretation='Input rate and graded-evidence diagnostic, not a Wang choice probability or human fit.')
