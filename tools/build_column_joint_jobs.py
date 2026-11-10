"""Prepare private, finite native workers from immutable requests."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone
import argparse,ast,base64,hashlib,json,lzma,os,shutil,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.research.column_joint import SCHEMA,BACKEND,DATA_PHASE,EvidenceCapsule,make_plan,mapping_key,batch_input
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind,read,sha
from tools.column_joint_source import verify,verify_notebook_job
from tools.build_class_shared_coupling_jobs import BOOT as OLD_BOOT
from decision.config import WangConfig

WORK=ROOT.parent/'work';BASE=WORK/'coupled_column_wang_20261106'
ACCOUNTS={'3class':[('yasharrs','yasharrs'),('yshahir','yshahir'),('aahm18766','aahm18766')],
          '4class':[('yasharrshahir','personal'),('ibrainbytes','ibrainbytes'),('barekati77','barekati77')]}
NEW_FILES=['behavioral/research/column_joint.py','behavioral/research/column_joint_input.py',
           'behavioral/research/column_joint_plan.py','behavioral/research/column_joint_gpu.py',
           'decision/cuda_toolchain.py','decision/protected_kinetic_validation.py']
BOOT=OLD_BOOT.replace('behavioral.research.class_shared_coupling_gpu','behavioral.research.column_joint_gpu')


def select(cap,protocol,task):
    fold=protocol['tasks'][task]['folds']['source'][0];allowed=set(fold['train_ids'])
    if task=='3class':
        old=read(WORK/'pooled_human_fit_20261105_v35/class_column_capsule_01/preparation.json')
        selection=deepcopy(old['pilot_selection'])
        if not set(selection['selected_source_ids']).issubset(allowed):raise ValueError('Old pilot escaped ownTRAIN')
        return selection
    chosen=[];blocks={}
    for label,name in enumerate(cap.classes):
        sources={r['source_id'] for r in cap.samples['test_noisy'] if r['source_id'] in allowed and r['label']==label}
        ranked=sorted(sources,key=lambda s:hashlib.sha256(('column-joint|seed0|'+name+'|'+s).encode()).hexdigest())
        for i,source in enumerate(ranked[:10]):chosen.append(source);blocks[source]=i%5
    rows=[dict(index=i,split='test_noisy',source_id=r['source_id'],label=r['label'],noise_level=r['noise_level'],
               inner_source_block=blocks[r['source_id']]) for i,r in enumerate(cap.samples['test_noisy']) if r['source_id'] in blocks]
    if len(rows)!=200 or any(sum(r['inner_source_block']==b for r in rows)!=40 for b in range(5)):
        raise ValueError('Balanced4x10source/five-noise selection required')
    return dict(rows=rows,image_indices=[r['index'] for r in rows],selected_source_ids=chosen,
                table_sha256=fingerprint(rows),TRAIN_signature=fold['train_signature'],human_outcomes_used=False)


def matched_preflight(task, cap, plan, saved_plan, batches, control_proof):
    """Reuse only controls whose stimulus and physical stream are still exact."""
    def streams(value):
        result = {}
        for batch in value['batches']:
            if batch['phase'] != DATA_PHASE:
                continue
            rows = result.setdefault(batch['setting']['id'], {})
            for slot, item in enumerate(batch['items']):
                if item is not None:
                    rows[item['index']] = (item['source_id'], item['label'], item['noise_level'], slot, item['repeat'])
        return result

    expected = next(iter(streams(saved_plan).values()))
    if plan['neural_seed'] != saved_plan['neural_seed'] or any(rows != expected for rows in streams(plan).values()):
        raise ValueError('Matched arm escaped the previously audited native stream')
    parent = cap.manifest['parent']
    if (parent['mapping_sha256'] != control_proof['parent_mapping_sha256']
            or parent['circuit'] != control_proof['physical_circuit']
            or plan['neural_seed'] != control_proof['native_seed']
            or len(expected) != control_proof['repeat0_rows']):
        raise ValueError('Matched lane parent differs from the cached control proof')
    visual_parity = 0
    for batch, cfg, evidence, gain, valid, physical, schedule, audit in batches:
        name = batch['setting']['evidence_case']
        if name not in cap.settings:
            continue
        p = cap.settings[name]
        if task == '3class':
            if p['log2_gain'] != 0 or p['contrast'] != .25 or not audit['human_supervision_used']:
                raise ValueError('K3 input gain, contrast and incumbent scope must remain fixed')
        else:
            from bridge.synaptic_image_capsule import batch_input as original_input
            if any(p[f'u{i}'] != 0 for i in range(3)) or not audit['visual_TRAIN_only']:
                raise ValueError('K4 requires the original visual-only connector with no column scaling')
            original = deepcopy(batch)
            original['setting'].update(evidence_case=parent['case'], contrast=p['contrast'])
            old_e, old_gain, old_valid, old_phys, old_schedule, old_audit = original_input(cap.base, original, cfg)
            if (not np.array_equal(evidence, old_e) or gain != old_gain or valid != old_valid
                    or physical != old_phys or not np.array_equal(schedule, old_schedule)
                    or not old_audit['visual_TRAIN_only']):
                raise ValueError('Zero-log K4 arm differs from the retained visual input route')
            visual_parity += len(valid) if batch['phase'] == DATA_PHASE else 0
    return dict(archived_reference_repeat0_rows=len(expected), exact_streams_match=True,
                independent_visual_input_paths_bit_exact=visual_parity)


def build(stamp, matched=None, *, publish_current=True):
    verify(ROOT)
    run=('column-joint-matched-' if matched else 'column-joint-')+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=WORK/'kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve all prepared runs')
    if shutil.disk_usage(ROOT.anchor).free<512*2**20+250*2**20:raise OSError('Need source/output forecast plus512MiB reserve')
    target.mkdir(parents=True);work.mkdir(parents=True);jobs=[];designs={};cold=[]
    protocol=read(WORK/'pooled_human_fit_20261101/protocol_01.json')
    templates={
        '3class':ROOT/'dist/kaggle_parallel_vision/goal35-class-column-20261105t113200z/jobs_manifest.json',
        '4class':ROOT/'dist/kaggle_parallel_vision/goal34-incumbent-repeat-compare-20261105t091334z/jobs_manifest.json'}
    for task in ('3class','4class'):
        initial=read(templates[task]);parent=next(j for j in initial['jobs'] if j['tasks']==[task])
        if matched:
            requests=matched['tasks'][task]['point_requests']
            accounts=ACCOUNTS[task][:1]
            if len(requests)!=2 or any(r['trial_index'] is not None for r in requests):
                raise ValueError('Exactly two matched controls outside Ax per task required')
        else:
            ax=read(BASE/'optimizer'/task/'state.json');requests=[r for r in ax['records'] if r['status']=='pending']
            accounts=ACCOUNTS[task]
            if len(requests)!=6:raise ValueError('Exactly six reserved initial points per task')
        for slot,(account,profile) in enumerate(accounts):
            selected=requests[slot*2:slot*2+2];directory=target/f'{task}-{account}';directory.mkdir()
            portable=work/'sources'/f'{task}-{account}';portable.mkdir(parents=True)
            with zipfile.ZipFile(parent['bundle_path']) as z:
                sm=json.loads(z.read('source_manifest.json'))
                if set(z.namelist())!=set(sm['files'])|{'source_manifest.json'}:raise ValueError('Unknown parent archive payload')
                if any(sm.get(k,False) for k in ('contains_human_data','human_outcomes_included','human_response_targets_included')):
                    raise ValueError('Private human data cannot enter a GPU source')
                for name,digest in sm['files'].items():
                    if name.startswith('wheelhouse/'):continue
                    destination=(portable/name).resolve()
                    if not destination.is_relative_to(portable.resolve()):raise ValueError('Source path escaped capsule')
                    raw=z.read(name)
                    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Frozen parent payload changed')
                    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(raw)
            for name in NEW_FILES:
                dest=portable/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
            original=read(portable/('class_column_evidence/manifest.json' if task=='3class' else 'class_shared_evidence/manifest.json'))
            m=dict(schema=SCHEMA,task=task,classes=original['classes'],identity=original['identity'],parent=original['parent'],
                points={},context='source_0',TRAIN_signature=protocol['tasks'][task]['folds']['source'][0]['train_signature'],
                raw_human_records_included=False,human_response_targets_included=False,SNN_training=False,
                per_image_normalization=False,probabilities_are_sensory_input=False)
            for point in selected:
                name='cj-'+point['evaluation_key'][:14]
                m['points'][name]=dict(parameters=point['parameters'],evaluation_key=point['evaluation_key'],
                    Ax_trial_index=point['trial_index'],mapping_sha256=mapping_key(m['parent']['mapping_sha256'],point['parameters'],int(task[0])))
            folder=portable/'column_joint_evidence';folder.mkdir();write_json(folder/'manifest.json',m)
            cap=EvidenceCapsule(folder,sha(folder/'manifest.json'),task,m['identity']['checkpoint_sha256'])
            selection=select(cap,protocol,task)
            spec=dict(reference_candidate=parent['native_plan']['reference_candidate'],anchor_batches=parent['native_plan']['batches'][:3],
                      parent_anchor_batch=parent['native_plan']['batches'][3],pilot_selection=selection,repeats=1)
            plan=make_plan(cap,task,spec)
            cfg=WangConfig(int(task[0]),batch_size=20,seed=plan['neural_seed'],stim_on_ms=50,stim_off_ms=1050)
            maximum=0.;paths=0;parity={}
            def checked_batches():
                nonlocal maximum, paths
                for b in plan['batches']:
                    e,gain,valid,physical,schedule,audit=batch_input(cap,b,cfg)
                    if physical.to_dict()!=b['setting']['circuit']:raise ValueError('Input changed physical circuit')
                    maximum=max(maximum,float(schedule.max()));paths+=len(valid) if b['phase']==DATA_PHASE else 0
                    yield b,cfg,e,gain,valid,physical,schedule,audit
            if matched:
                control=matched['tasks'][task]['cached_reference']
                saved_plan=matched['tasks'][task]['prior_native_plan']
                parity=matched_preflight(task,cap,plan,saved_plan,checked_batches(),control)
                if parent['decision_readout']!=control['locked_readout']:
                    raise ValueError('Matched arm readout differs from cached physical reference')
            else:
                for _ in checked_batches():
                    pass
            if paths!=plan['coverage']['native_data_paths']:raise ValueError('Native data count differs')
            files={p.relative_to(portable).as_posix():sha(p) for p in portable.rglob('*') if p.is_file() and p.name!='source_manifest.json'}
            source_manifest=dict(schema='private_precontrast_column_joint_source_v1',files=files,
                contains_human_data=False,human_outcomes_included=False,human_response_targets_included=False,
                contains_vision_weights=False,contains_human_TRAIN_learned_parameters=(not matched or task=='3class'),
                parent_bundle_sha256=parent['bundle_sha256'],RFF_dimensions=256,neural_source_unchanged=True)
            write_json(portable/'source_manifest.json',source_manifest)
            bundle=work/'sources'/f'{task}-{account}.zip'
            with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
                for name in [*sorted(files),'source_manifest.json']:z.write(portable/name,name)
            name=f'wang-cj-{task[0]}c-{slot}';job=deepcopy(parent)
            job.pop('notebook_sha256',None)
            for key in list(job):
                if key.startswith(('Ax_','class_column','class_shared','incumbent_repeat','repeat_compare')):job.pop(key,None)
            job.update(job=name,account=account,profile=profile,directory=str(directory),run_id=run,
                kernel_slug=account+'/'+name+'-'+stamp,stage='precontrast_column_joint_native_optimization',
                family='Frozen RFF256: precontrast class columns plus gain/contrast',operation='actual_native_Ax_evaluation',
                bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),
                bundle_input=dict(ref=account+'/cj-src-'+sha(bundle)[:12],file_name='column_joint_source.bin',sha256=sha(bundle),is_private=True,version=1),
                evidence_capsule=dict(relative_directory='column_joint_evidence',manifest_sha256=sha(folder/'manifest.json')),
                evidence_origin_manifest=str((folder/'manifest.json').resolve()),
                circuit_variant='precontrast_column_joint_fixed_intrinsic_v1',native_execution=BACKEND,native_plan=plan,
                native_seed=plan['neural_seed'],coupling_fitting=True,recurrent_fitting=False,snn_training=False,
                human_fitting=False,human_data_uploaded=False,human_supervised_connector=True,connector_weights_changed=True,
                raw_human_records_included=False,column_joint_spec=spec,column_joint_requests=selected,
                required_GPU_workers=2,requested_machine_shape='NvidiaTeslaT4',gpu_required=True,changed_parameters=[],
                new_native_image_paths=paths,expected_version_number=1,no_automatic_next_stage=True,no_automatic_retry=False,
                wall_seconds=43200,software_notebook_cap_seconds=None,software_gpu_account_cap_seconds=None)
            if matched:
                connector=task=='3class'
                job.update(operation='actual_native_matched_control',column_joint_lane=matched['tasks'][task]['lane'],
                    matched_registration=matched['registration'],coupling_fitting=connector,
                    human_supervised_connector=connector,connector_weights_changed=connector,
                    varied_sensory_parameters=['relative_class_columns'] if connector else ['gain','contrast'])
            job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
            encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
            body=BOOT.replace('JOB_LITERAL',repr(encoded));ast.parse(body)
            nb=directory/'native_images.ipynb';write_json(nb,dict(nbformat=4,nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
                cells=[dict(cell_type='markdown',metadata={},source='# Private full Wang column/gain/contrast pilot\nRFF256 and intrinsic circuit fixed; no human rows uploaded.'),
                       dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
            job['notebook_sha256']=sha(nb)
            verify_notebook_job(nb,job)
            write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
                code_file=nb.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,
                enable_internet=True,dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4'))
            write_json(directory/'job-spec.json',job);jobs.append(job);designs[name]=dict(spec=spec,point_requests=selected)
            cold.append(dict(job=name,maximum_input_Hz=maximum,native_data_paths=paths,portable=str(portable.resolve()),**parity))
    design_path=work/'native_measurement_design.json'
    design=dict(schema='precontrast_column_joint_native_design_v1',run_id=run,jobs=designs,
        source_sha256={p:sha(ROOT/p) for p in NEW_FILES},raw_humans_uploaded=False,new_SNN_training=False)
    if matched:
        design.update(matched_registration=matched['registration'])
    write_json(design_path,design)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,
        round_id='20261031t201300z',stage='precontrast_column_joint_native_optimization',native_measurement_design=bind(design_path),jobs=jobs))
    state=work/'deployment.json';write_json(state,dict(schema='parallel_vision_deployment_v1',run_id=run,jobs_manifest=str(manifest.resolve()),
        jobs={j['job']:dict(ref=j['kernel_slug'],account=j['account'],profile=j['profile'],status='PREPARED_NOT_SUBMITTED',version_number=None) for j in jobs}))
    proof=work/'input_preflight_01.json';write_json(proof,dict(status='verified_not_submitted',jobs_manifest=bind(manifest),
        checked=cold,all_frozen_physical_sources_retained=True,all_input_schedules_valid=True,new_remote_submissions=0))
    result=dict(status='prepared_not_submitted',jobs_manifest=bind(manifest),state=str(state.resolve()),proof=bind(proof),
        input_weight_backup_root=str((WORK/'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights').resolve()))
    write_json(work/'preparation.json',result)
    if not matched and publish_current:
        write_json(BASE/'current_wave.json',result)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stamp', required=True)
    p.add_argument('--keep-current-pointer', action='store_true',
                   help='Prepare an independent offline wave without replacing the current-wave pointer')
    a = p.parse_args()
    print(json.dumps(build(a.stamp, publish_current=not a.keep_current_pointer)))
