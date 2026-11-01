"""Independent audit of control-qualified full-Wang image screens.

The completed matched-case verifier remains byte-preserved. Its numerical
audit body is reused with two explicit dependencies: the new scope check and
the control-proof-derived plan reconstruction. No original module globals are
patched. Before that audit, actual control endpoints, their immutable proof,
the entire native parent and the retained budget authorization are checked.
This collector alone neither prepares nor submits an experiment.
"""
from __future__ import annotations
import argparse,json,math,sys,types,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.control_eligibility import preferred_response
from behavioral.research import case_control_feasible_image_plan as protocol
from tools import collect_frozen_case_wang as native
from tools.collect_case_intrinsic_controls import budget_scope

KERNEL_SHA256='160e59013a96c6b41a7a3df38dbfb313144f49bb2084e81e1056bb3db866dac7'
PLAN_MODULE='behavioral/research/case_control_feasible_image_plan.py'


def require(value,message):
    if not value:raise ValueError(message)


def control_statistics(rows,candidates,k):
    """Recompute the technical witnesses from the actual verified endpoints."""
    ids={c['id'] for c in candidates};background={};preferred={}
    require(type(k) is int and k in (3,4),'An explicit three/four-choice control task is required')
    require(len(rows)==640*7,'Complete640-path/seven-threshold control endpoints required')
    for row in rows:
        choice,tie,timeout=(row[name] for name in ('choice','tie','timeout'))
        require(type(choice) is int and -1<=choice<k and type(tie) is bool and type(timeout) is bool
            and ((choice>=0 and not tie and not timeout) or (choice==-1 and tie!=timeout)),
            'Each control path needs one literal disjoint decision/tie/timeout outcome')
        if choice>=0:
            require(all(type(row[name]) in (int,float) and math.isfinite(row[name]) and row[name]>=0
                for name in ('L_s','gap_hz')),'A unique control response needs finite nonnegative neural time/gap')
    for candidate in ids:
        background[candidate]={};preferred[candidate]={}
        for threshold in THRESHOLDS:
            group=[r for r in rows if r['candidate']==candidate and r['threshold_hz']==threshold]
            require(len(group)==40 and len({(r['batch'],r['slot']) for r in group})==40,
                    'Repeated or missing physical control endpoint')
            bg=[r for r in group if r['phase']=='background_control']
            rotating=[r for r in group if r['phase']=='rotating_control']
            require(len(bg)==len(rotating)==20 and {r.get('control') for r in bg}=={'background'}
                and all(r.get('control') in ('equal','preferred') for r in rotating),
                'A control endpoint is not the declared physical condition')
            key=str(threshold)
            background[candidate][key]=sum(not r['timeout'] for r in bg)
            preferred[candidate][key]=preferred_response(rotating,[r['choice'] for r in rotating],k)
    require({r['candidate'] for r in rows}==ids,'Unexpected physical control coordinate')
    return background,preferred


def checked_control(job):
    binding=job['case_control_selection'];proof_path=Path(binding['proof'])
    require(sha(proof_path)==binding['proof_sha256'],'Control proof changed')
    proof=read(proof_path);jobs_path=Path(binding['job_manifest']);state_path=Path(binding['state'])
    require(proof['schema']=='case_intrinsic_controls_verified_bank_v1' and proof['status']=='verified'
        and sha(jobs_path)==binding['job_manifest_sha256']==proof['jobs_manifest_sha256']
        and sha(state_path)==binding['state_sha256']==proof['deployment_sha256'],
        'Completed control provenance changed')
    manifest,state=read(jobs_path),read(state_path)
    require(manifest['run_id']==state['run_id']==proof['run_id'],'Control deployment identity differs')
    control_job=next(j for j in manifest['jobs'] if j['kernel_slug']==binding['ref'])
    summary=next(j for j in proof['jobs'] if j['ref']==binding['ref'])
    saved=state['jobs'][control_job['job']]
    require(saved['status']=='COMPLETE' and saved['version_number']==binding['version']==1
        and saved['ref']==binding['ref'] and control_job['tasks']==job['tasks']
        and summary['task']==binding['task']==job['tasks'][0] and summary['status']=='verified'
        and summary['errors']==[],'An exact completed matching control version is required')
    inventory=Path(binding['inventory']);endpoints=Path(binding['endpoint_path'])
    require(sha(inventory)==binding['inventory_sha256']==summary['inventory_sha256']
        and read(inventory)['backup_complete'] is True
        and str(endpoints)==summary['endpoint_path']
        and sha(endpoints)==binding['endpoint_sha256']==summary['endpoint_sha256'],
        'Published control files or endpoints changed')
    candidates=control_job['native_plan']['candidates'];protocol.checked_grid(candidates)
    require(summary['plan_sha256']==control_job['native_plan']['plan_sha256']
        and summary['source_bundle_sha256']==control_job['bundle_sha256']
        and sha(control_job['bundle_path'])==control_job['bundle_sha256'],
        'Native control source or plan changed')
    rows=read_endpoints(endpoints);plan=control_job['native_plan']
    for row in rows:
        require(type(row['batch']) is int and 0<=row['batch']<len(plan['batches'])
            and type(row['slot']) is int and 0<=row['slot']<20,'Invalid physical control path')
        batch=plan['batches'][row['batch']];item=batch['items'][row['slot']]
        require(row['candidate']==batch['setting']['id'] and row['setting']==batch['setting']
            and row['phase']==batch['phase'] and row['task']==job['tasks'][0]
            and all(row.get(k)==v for k,v in item.items())
            and row['threshold_hz'] in THRESHOLDS
            and row['physical_native_path']==dict(ref=binding['ref'],version=1,batch=row['batch'],slot=row['slot'],seed=1729),
            'A technical endpoint differs from its exact registered control/slot')
    background,preferred=control_statistics(rows,candidates,job['n_choices'])
    require(background==summary['background_crossings'] and preferred==summary['preferred_controls'],
        'Control feasibility statistics do not reproduce actual endpoints')
    selection=protocol.select_coordinates(summary,job['tasks'][0],candidates)
    require(binding['selection']==selection and binding['selected_coordinates']==selection['selected_coordinates'],
        'Coordinates were not selected by the registered outcome-independent geometry')
    expected={p['control_candidate_id']:p['qualifying_thresholds_hz'] for p in selection['selected_coordinates']}
    require(binding['qualifying_policies']==expected,'Qualifying control threshold witnesses changed')
    return summary,candidates,selection


def parent_lineage(job):
    parent=Path(job['native_parent_bundle_path']);jobs_path=Path(job['native_parent_jobs_manifest'])
    proof_path=Path(job['native_parent_proof'])
    require(sha(parent)==job['native_parent_bundle_sha256']
        and sha(jobs_path)==job['native_parent_jobs_manifest_sha256']
        and sha(proof_path)==job['native_parent_proof_sha256'],'Native case parent changed')
    proof=read(proof_path);manifest=read(jobs_path)
    require(proof['schema']=='matched_frozen_SNN_wang_verified_bank_v1' and proof['status']=='verified'
        and proof['jobs_manifest_sha256']==sha(jobs_path),'Independent matched-case parent required')
    base=next(j for j in manifest['jobs'] if j['kernel_slug']==job['native_parent_ref'])
    summary=next(j for j in proof['jobs'] if j['ref']==job['native_parent_ref'])
    parent_root=ROOT.parent/'work/kaggle_parallel_vision'/proof['run_id']
    parent_state=parent_root/'deployment.json';parent_inventory=parent_root/'artifact_inventory'/(base['job']+'.json')
    require(sha(parent_state)==proof['deployment_sha256']
        and sha(parent_inventory)==summary['inventory_sha256'] and read(parent_inventory)['backup_complete'] is True
        and sha(summary['endpoint_path'])==summary['endpoint_sha256'],
        'The independently verified parent deployment, files or endpoints changed')
    parent_saved=read(parent_state)['jobs'][base['job']]
    require(parent_saved['status']=='COMPLETE' and parent_saved['version_number']==1
        and parent_saved['ref']==job['native_parent_ref'],'Exact completed native parent required')
    require(summary['status']=='verified' and summary['version']==1 and summary['errors']==[]
        and summary['source_bundle_sha256']==base['bundle_sha256']==sha(parent)
        and base['tasks']==job['tasks'] and base['snn_case']==job['snn_case']
        and base['snn_case_identity']==job['snn_case_identity']
        and base['expected_checkpoint_sha256']==job['expected_checkpoint_sha256']
        and base['evidence_capsule']==job['evidence_capsule'],
        'The frozen SNN, activation, mapping or native parent was substituted')
    with zipfile.ZipFile(parent) as archive:
        old=json.loads(archive.read('source_manifest.json'))
        require(set(archive.namelist())==set(old['files'])|{'source_manifest.json'},'Uninventoried native parent')
        import hashlib
        require(all(hashlib.sha256(archive.read(n)).hexdigest()==d for n,d in old['files'].items()),
            'A parent source byte differs from its manifest')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Image source bundle changed')
        source=json.loads(archive.read('source_manifest.json'))
        names=archive.namelist()
        require(len(names)==len(set(names)) and set(names)==set(source['files'])|{'source_manifest.json'},
            'Uninventoried or repeated image source bytes')
        require(all(hashlib.sha256(archive.read(n)).hexdigest()==digest for n,digest in source['files'].items()),
            'An image source payload differs from its manifest')
    require(source['image_parent_bundle_sha256']==sha(parent)
        and source['image_retained_files_sha256']==old['files']
        and set(source['files'])==set(old['files'])|{PLAN_MODULE}
        and all(source['files'][n]==digest for n,digest in old['files'].items())
        and source['files'][PLAN_MODULE]==sha(ROOT/PLAN_MODULE),
        'Only the registered image-plan module may extend the entire retained parent')
    return dict(parent_ref=base['kernel_slug'],parent_proof_sha256=sha(proof_path),
        parent_bundle_sha256=sha(parent),all_parent_files_preserved=True,retained_files=len(old['files']))


def scope(job):
    require(job.get('case_control_feasible_image_search') is True
        and job.get('frozen_case_comparison') is False and job.get('kernel_comparison') is False
        and job.get('recurrent_fitting') is True and job.get('snn_training') is False
        and job.get('human_data_uploaded') is False and job.get('human_fitting') is False
        and job['snn_case'] in ('original','trained')
        and job['native_plan']['stage']==protocol.STAGE
        and job['varied_intrinsic_dimensions']==['w_plus','inhibition_scale']
        and job['native_plan']['sources_per_class']==10 and job.get('native_execution') is None,
        'Explicit control-qualified frozen-case serial full-Wang image scope required')
    summary,candidates,selection=checked_control(job)
    require(job['native_plan']['candidates']==protocol.candidates(summary,job['tasks'][0],candidates),
        'Physical image settings changed after control qualification')
    return dict(intrinsic_optimization_performed=True,snn_training_performed_in_this_job=False,
        original_full_neuron_count_preserved=True,case=job['snn_case'],
        actual_varied_factors=['sensory gain','w_plus','inhibition_scale'],
        image_or_human_scores_used_for_coordinate_selection=False,
        selection=selection,full_human_fit_acceptance_met=False)


def reconstruct_plan(job,capsule):
    summary,candidates,_=checked_control(job)
    return protocol.make_plan(capsule,job['tasks'][0],summary,candidates)


def numerical_auditor():
    """Reuse the exact checked body without patching its original namespace."""
    require(sha(native.__file__)==KERNEL_SHA256,'The retained numerical verification kernel changed')
    namespace=dict(native.verify.__globals__,controlled_coupling_scope=scope,reconstruct_plan=reconstruct_plan)
    return types.FunctionType(native.verify.__code__,namespace,'verify_control_qualified_images',native.verify.__defaults__)


def verify(job,saved,root,output):
    try:
        scope(job);budget_scope(job);lineage=parent_lineage(job)
        result=numerical_auditor()(job,saved,root,output)
        if result['status']=='verified':
            coverage=job['native_plan']['coverage']
            require(result['native_trials']==coverage['native_paths'],'Full control-qualified native coverage differs')
            result.update(control_qualified_image_coverage=coverage,native_parent_lineage=lineage,
                human_fitting_allowed_only_locally=True,new_coordinate_values=0,full_human_fit_acceptance_met=False)
        return result
    except (ValueError,KeyError,TypeError,OSError,IndexError,StopIteration) as exc:
        return dict(task=job['tasks'][0],ref=job['kernel_slug'],version=1,status='invalid',
            errors=[type(exc).__name__+': '+str(exc)],full_human_fit_acceptance_met=False)


def collect(jobs,state,output):
    jobs,state,output=(Path(p).resolve() for p in (jobs,state,output))
    if output.exists():raise FileExistsError('Keep each image-search verification immutable')
    manifest,deploy=read(jobs),read(state)
    require(manifest['run_id']==deploy['run_id'] and len(manifest['jobs'])==1,'One matching native case per verification required')
    output.mkdir(parents=True)
    result=dict(schema='case_control_feasible_images_verified_bank_v1',run_id=manifest['run_id'],
        cohort_sha256=manifest['jobs'][0]['cohort_sha256'],jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),
        collector_sha256=sha(__file__),verification_kernel_sha256=KERNEL_SHA256,
        jobs=[verify(j,deploy['jobs'][j['job']],state.parent,output) for j in manifest['jobs']])
    result['status']='verified' if all(j['status']=='verified' for j in result['jobs']) else 'incomplete_or_invalid'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[{k:j.get(k) for k in ('task','status','native_trials','errors')} for j in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 1)
