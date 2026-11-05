"""OwnTRAIN scoring for the new connection family; legacy banks stay legacy.

Reuse the unchanged reference/target/observer contract only for its original
reference. New candidate provenance and three-dimensional identities have
their own parser; no new human-supervised head masquerades as a visual head.
"""
from pathlib import Path
import json,zipfile
from behavioral.research.goal32_native_objective import (
    bind,read,bound,sha,joint_from_raw,calibrate_and_verify,choice_gate,REQUIRED_SOURCES as PARENT_SOURCES)
from behavioral.research.class_shared_coupling_contract import BANK_SCHEMA,SOURCE_CONTRACT
from behavioral.research.class_shared_coupling_plan import load_capsule,reconstruct_plan,DATA_PHASE,NATIVE_SEED
from behavioral.research.class_shared_coupling_validation import validate_rows
from behavioral.research.population_gain_fit import metrics,GUARDS
from behavioral.pilot.observation import make_native
from bridge.class_shared_coupling_capsule import mapping_identity,parameters,FIELDS

SCHEMA='goal33_class_shared_native_objective_registration_v33'
REQUIRED_SOURCES=tuple(dict.fromkeys((*PARENT_SOURCES,*SOURCE_CONTRACT,
    'behavioral/research/class_shared_coupling_objective.py','tools/score_class_shared_coupling.py')))


def check_family_manifest(actual,template):
    variable={'parameters','mapping_sha256'}
    if (set(actual)!=FIELDS or set(template)!=FIELDS
            or any(actual[n]!=template[n] for n in FIELDS-variable)
            or actual['mapping_sha256']!=mapping_identity(actual)):
        raise ValueError('New point changed the frozen supervised connection family')
    parameters(actual['parameters'])


def registration_inputs(registration,task):
    reg=read(registration);prior=bound(reg['prior_Ax_objective'])
    common=('protocol','stimulus_preparation','confidence_families','objective_formula',
            'choice_guards','nonworse_tolerance','attempt_watchdogs_seconds','max_nfev')
    if (reg['schema']!=SCHEMA or reg['context']!='source_0' or reg['held_outcomes_used']
            or reg['max_fit_processes']!=2 or reg['threads_per_process']!=1
            or reg['choice_guards']!=list(GUARDS) or reg['nonworse_tolerance']!=1e-12
            or any(reg[n]!=prior[n] for n in common)
            or not set(REQUIRED_SOURCES).issubset(reg['source_sha256'])):
        raise ValueError('Original objective, separate guards and matched reporting freedom required')
    root=Path(__file__).resolve().parents[2]
    for name,digest in reg['source_sha256'].items():
        if sha(root/name)!=digest:raise ValueError('Registered observer/native/scorer source changed: '+name)
    for name in ('template_manifest','parent_fixture','parent_measurement'):
        spec=reg['families'][task][name]
        if bind(spec['path'])!=spec:raise ValueError('Registered fixed family provenance changed')
    template=bound(reg['families'][task]['template_manifest'])
    if template['parameters']!=dict(mix=0.,gain=1.,temporal_tilt=0.):
        raise ValueError('Registered identity template required')
    return reg


def load_native_entry(bank_path,registration,task,parameter_key,stimuli,policy):
    reg=read(registration);bank=read(bank_path)
    if bank.get('schema')!=BANK_SCHEMA or bank.get('status')!='verified':
        raise ValueError('An independently verified NEW connection bank is required')
    matches=[e for e in bank['candidates'] if e['task']==task and e['parameter_key']==parameter_key]
    if len(matches)!=1:raise ValueError('Exactly one new connection point required')
    entry=matches[0];manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state']);design=bound(bank['design'])
    if (design['bindings']['objective_registration']!=bind(registration)
            or design['run_id']!=manifest['run_id'] or terminal['run_id']!=manifest['run_id']
            or manifest['native_measurement_design']!=bank['design']):
        raise ValueError('New point not owned by its registered objective/run')
    expected={n:reg['source_sha256'][n] for n in SOURCE_CONTRACT}
    if bank['collector_source_sha256']!=expected:raise ValueError('Independent native source contract differs')
    jobs={j['job']:j for j in manifest['jobs']};proofs={p['job']:p for p in bank['jobs']}
    if (len(jobs)!=len(manifest['jobs']) or len(proofs)!=len(bank['jobs'])
            or set(jobs)!=set(proofs) or set(jobs)!=set(design['jobs'])):
        raise ValueError('Every new job needs one independent preserved proof')
    job=jobs[entry['job']];proof=proofs[entry['job']];saved=terminal['jobs'][entry['job']]
    if (proof['status']!='verified' or saved['status']!='COMPLETE' or saved['version_number']!=1
            or saved['ref']!=job['kernel_slug'] or job['expected_version_number']!=1 or job['tasks']!=[task]
            or job['class_shared_coupling_design']!=design['jobs'][job['job']]
            or job['objective_registration_sha256']!=bind(registration)['sha256']
            or job['parent_anchor']!=reg['families'][task]['parent_anchor']):
        raise ValueError('New coupling job/version/fixed-parent provenance differs')
    parent_proof=proof['fixed_parent_anchor'];anchor=reg['families'][task]['parent_anchor']
    if (parent_proof['status']!='verified' or parent_proof['anchor_sha256']!=anchor['sha256']
            or not parent_proof['checks']['passed'] or not all(parent_proof['checks']['checks'].values())
            or any(parent_proof[name]!=anchor[expected] for name,expected in (
                ('source_ref','ref'),('source_version','version'),('source_batch','batch')))
            or proof['old_anchor']['status']!='verified' or proof['parallel']['status']!='verified'):
        raise ValueError('Independent actual-parent and original physical replay gates required')
    inv=bound(proof['inventory']);run=Path(bank['terminal_state']['path']).parent
    if (Path(proof['inventory']['path']).resolve()!=(run/'artifact_inventory'/(job['job']+'.json')).resolve()
            or not inv['backup_complete'] or inv['version_number']!=1 or inv['ref']!=job['kernel_slug']
            or inv['job']!=job['job'] or inv['account']!=job['account'] or not inv['files']
            or any(f['backup_status'] not in ('downloaded','verified') for f in inv['files'])
            or proof['published_files']!=len(inv['files'])):
        raise ValueError('Full exact-v1 preservation required')
    if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Native source container changed')
    with zipfile.ZipFile(job['bundle_path']) as z:
        sm=json.loads(z.read('source_manifest.json'))
        if any(sm['files'].get(n)!=digest for n,digest in expected.items()):
            raise ValueError('Actual source numerical/collector/input contract differs')
        capspec=job['evidence_capsule'];name=capspec['relative_directory'].rstrip('/')+'/manifest.json'
        if sm['files'].get(name)!=capspec['manifest_sha256'] or sha(job['evidence_origin_manifest'])!=capspec['manifest_sha256']:
            raise ValueError('Actual transferred input manifest differs')
    capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,capspec['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
    check_family_manifest(capsule.manifest,bound(reg['families'][task]['template_manifest']))
    plan=reconstruct_plan(job,capsule);n=180*int(task[0])
    if (entry['coupling_point']!=plan['point'] or entry['candidate']!=plan['candidates'][0]
            or entry['parameters']!=plan['point']['parameters'] or entry['native_paths']!=n
            or entry['image_indices']!=list(range(n)) or entry['native_repeats_per_image']!=1
            or not entry['human_supervised_connector'] or not entry['connector_weights_changed']
            or entry['intrinsic_parameters_changed'] or not entry['full_presented_stimulus_coverage']
            or entry['final_R10_confirmation'] or job['decision_readout']!=policy):
        raise ValueError('New full-R1 effective connection/readout differs')
    endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])
    if bind(endpoint['path'])!=endpoint:raise ValueError('Native endpoint bytes changed')
    samples={s['index']:s for s in stimuli};rows=[]
    if set(samples)!=set(range(n)):raise ValueError('Original full stimulus metadata required')
    with Path(endpoint['path']).open(encoding='utf-8') as stream:
        for line in stream:
            r=json.loads(line);i=r['index'];p=r['physical_native_path']
            if (type(r['choice']) is not int or type(r['tie']) is not bool or type(r['timeout']) is not bool
                    or i not in samples or any(r[n]!=samples[i][n] for n in ('source_id','label','noise_level'))
                    or p['ref']!=job['kernel_slug'] or r['phase']!=DATA_PHASE):
                raise ValueError('Actual source/image/noise/circuit identity differs')
            if r['choice']>=0:
                import math
                if (not 0<=r['choice']<int(task[0]) or r['tie'] or r['timeout']
                        or any(r[n] is None or not math.isfinite(r[n]) or r[n]<0 for n in ('L_s','gap_hz'))):
                    raise ValueError('Unique native decisions need finite latency/gap')
            elif r['choice']!=-1 or bool(r['tie'])==bool(r['timeout']):
                raise ValueError('Actual ties/timeouts cannot be fabricated decisions')
            rows.append(r)
    validate_rows(rows,plan,policy)
    return bank,entry,rows,endpoint,capsule


def prepare(registration,bank_path,reference_bank_path,task,parameter_key):
    reg=registration_inputs(registration,task)
    if bind(reference_bank_path)!=reg['reference_bank']:raise ValueError('Unchanged matched reference required')
    from tools.score_goal33_native_point import prepare as old_reference,reference_identity
    from behavioral.research.joint_intrinsic_domain import key as old_key
    # This call verifies ONLY its original old reference, never a new candidate.
    d=old_reference(reg['prior_Ax_objective']['path'],reference_bank_path,reference_bank_path,task,old_key(task,'source_0',[.5]*6))
    cache_identity=reference_identity(d,task,reg['prior_Ax_objective']['path'])
    prior=bound(reg['prior_Ax_objective']);stimprep=bound(prior['stimulus_preparation']);stimuli=bound(stimprep['tasks'][task]['stimulus_plan'])['stimuli']
    bank,entry,allrows,endpoint,capsule=load_native_entry(bank_path,registration,task,parameter_key,stimuli,
                                                       reg['readout_policies'][task])
    fold=d['fold'];sources=set(fold['train_ids']);rows=[r for r in allrows if r['source_id'] in sources]
    if capsule.manifest['TRAIN_signature']!=fold['train_signature'] or len(rows)*20!=len(d['train']):
        raise ValueError('New connection ownTRAIN sources/people changed')
    def streams(rows):return {r['index']:tuple(r[n] for n in ('source_id','label','noise_level','slot','repeat','native_seed')) for r in rows}
    if streams(rows)!=streams(d['reference']):raise ValueError('Candidate/reference physical streams not paired')
    models=dict(candidate=metrics(d['target'].matrix,make_native(rows,int(task[0])).matrix,int(task[0])),reference=d['models']['reference'])
    d.update(reg=dict(d['reg'],**reg),rows=rows,entry=entry,endpoint=endpoint,bank=bank,models=models,
        gate=choice_gate(models['candidate'],models['reference'],entry['readout_eligible'] and d['gate']['controls_eligible']),
        reference_cache_identity=cache_identity)
    return d
