"""Prospective private K3 SG/STDP pilot preparation; no upload or execution.

The existing physical parent, dataset versions and vendor are explicit. All
previous account attempts remain charged to the approved phase.
Only a separately reviewed operator invocation can create a local notebook;
this module never authenticates, submits, changes access or starts training.
"""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.prepare_control_feasible_case_images import approved_budget,PHASE,BUDGET_ROUNDS

ACCOUNT='ibrainbytes'
PROFILE='ibrainbytes'
DRIVER='vision/paired_sg_stdp_training.py'
SURROGATE='vision/surrogate_conv3.py'
START_CHECKPOINT='464435a46972290e7a4692b1c23d99f43355c738846de4192ea80ddcdd5eb19e'
SETTINGS=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.)


def physical_parent(capsule,activation_metadata):
    capsule,activation_metadata=(Path(p).resolve() for p in (capsule,activation_metadata))
    m,meta=read(capsule),read(activation_metadata);identity=m['identity'];threshold=meta['channel_thresholds']
    values=np.asarray(threshold['values'],dtype=np.float32)
    if (m.get('schema')!='prepared_frozen_case_evidence_v1' or m.get('status')!='prepared'
            or m.get('task')!='3class' or m.get('case')!='physical_initial'
            or m['classes']!=['cow','dog','horse'] or identity['classes']!=m['classes'] or identity['task']!='3class'
            or identity['checkpoint_sha256']!=START_CHECKPOINT or identity['model_settings']!=SETTINGS
            or identity['profile']!='gray_background' or meta['task']!='3class' or meta['preprocessing']!='gray_background'
            or meta['classes']!=m['classes'] or meta['geometry']!=[30,400,15,15]
            or meta['model_settings']!=SETTINGS or meta['model_class']!='IncomingMassVisionModel'
            or values.shape!=(400,) or not np.isfinite(values).all() or np.any((values<=0)|(values>10))
            or hashlib.sha256(values.tobytes()).hexdigest()!=threshold['sha256']
            or threshold['sha256']!=identity['channel_threshold_sha256'] or threshold['frozen_during_training'] is not True
            or m.get('human_data_included') or m.get('test_training')):
        raise ValueError('Same original K3 physical parent and saved INITIAL-derived threshold identity required')
    return identity,threshold,dict(physical_capsule=str(capsule),physical_capsule_sha256=sha(capsule),
        activation_metadata=str(activation_metadata),activation_metadata_sha256=sha(activation_metadata),
        scope='Only physical activation/initial identity imported; no existing mapping, human outcomes or TEST features enter training')


def vision_bundle(root):
    root=Path(root);files={}
    for path in sorted((root/'vision').glob('*.py')):files['vision/'+path.name]=path.read_bytes()
    required={DRIVER,SURROGATE,'vision/model.py','vision/research_training.py','vision/gray_noise.py',
              'vision/homeostatic_controls.py','vision/multiwinner_learning.py','vision/reward.py'}
    if not required<=set(files):raise ValueError('Complete paired vision learning modules required')
    manifest=dict(schema='paired_sg_stdp_vision_source_v1',files={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},
        retained_vision_files_sha256={n:hashlib.sha256(b).hexdigest() for n,b in files.items() if n not in (DRIVER,SURROGATE)},
        separate_new_modules=[DRIVER,SURROGATE],human_data_included=False,contains_checkpoint_weights=False,
        actual_snn_training='Explicit paired K3 Conv3-only job, no launch by source assembly',
        learning_rules=['supervised surrogate gradient','existing k8 class-modulated additive STDP'],
        biologically_equivalent_learning_rules=False)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(dict(files,**{'source_manifest.json':json.dumps(manifest,sort_keys=True).encode()}).items()):
            item=zipfile.ZipInfo(name,(1980,1,1,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(item,data)
    return stream.getvalue(),manifest


def execution():
    from tools.build_matched_snn_jobs import execution as parent_execution
    code=parent_execution('rstdp');old='from vision.balanced_retraining import run as run'
    if old not in code or "JOB['wall_seconds']-295" not in code:raise ValueError('Preserved bounded training notebook template changed')
    code=code.replace(old,'from vision.paired_sg_stdp_training import run as run')
    # The driver stops paired work at wall-300s. Unlike the old template's
    # 5-second interval, permit up to270s for atomic model/RNG/optimizer saves.
    code=code.replace("JOB['wall_seconds']-295","JOB['wall_seconds']-30")
    ast.parse(code)
    return code


def prepare(*,part,physical_capsule,activation_metadata,qualification_proof,approval,approval_sha256,root=ROOT):
    root=Path(root).resolve()
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Explicit unique safe preparation part required')
    identity,threshold,parent=physical_parent(physical_capsule,activation_metadata)
    from tools.build_kernel_wang_sampling import qualified_account
    qualification=qualified_account(ACCOUNT,PHASE,qualification_proof)
    if (qualification.get('qualification_phase')!=PHASE or qualification.get('current_phase')!=PHASE
            or qualification.get('requires_fresh_worker_CUDA_gate') is not True):
        raise ValueError('Current-phase verified isolated ibrainbytes CUDA qualification required')
    from tools.build_kernel_wang_jobs import scoped_costs,BUDGET_ROUNDS as retained_rounds
    if tuple(retained_rounds)!=BUDGET_ROUNDS:raise ValueError('Related retained budget rounds changed')
    used,attempts=scoped_costs(ACCOUNT)
    budget,authorization=approved_budget(approval,approval_sha256,ACCOUNT,used,3600)
    from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS
    vendor,provenance=vendor_bundle(DEFAULT_VENDOR_ROOT);source,manifest=vision_bundle(root)
    run_id=PHASE+'-'+part;target=root/'dist/kaggle_parallel_vision'/run_id;work=root.parent/'work/kaggle_parallel_vision'/run_id
    if target.exists() or work.exists():raise FileExistsError('Keep every pilot preparation immutable; no retries/overwrites')
    target.mkdir(parents=True);work.mkdir(parents=True)
    bundle=target/'source.zip';bundle.write_bytes(source);(target/'vendor.zip').write_bytes(vendor)
    name='snn-paired-sg-stdp-3c';directory=target/name;directory.mkdir();slug=ACCOUNT+'/'+name+'-'+part
    if len(slug.split('/')[1])>50:raise ValueError('Explicit notebook slug exceeds50characters')
    job=dict(job=name,account=ACCOUNT,profile=PROFILE,tasks=['3class'],profiles=['gray_background'],
        run_id=run_id,round_id=PHASE,directory=str(directory.resolve()),kernel_slug=slug,expected_version_number=1,
        stage='research_paired_sg_stdp_pilot',operation='train',family='paired_sg_stdp',model_entrypoint='vision.paired_sg_stdp_training.run',
        expected_input_versions=INPUTS,expected_checkpoint_sha256={'3class':START_CHECKPOINT},initial_identity=identity,
        fixed_channel_thresholds=threshold,physical_parent=parent,training_initial_model_settings=SETTINGS,
        bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),vendor_sha256=hashlib.sha256(vendor).hexdigest(),
        retained_vision_files_sha256=manifest['retained_vision_files_sha256'],new_learning_modules=[DRIVER,SURROGATE],
        requested_machine_shape='NvidiaTeslaT4',gpu_required=True,qualification=qualification,
        wall_seconds=budget,save_reserve_seconds=300,reserved_save_seconds=300,round_account_budget_seconds=18000,
        phase_budget_authorization=authorization,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        budget_related_rounds=list(BUDGET_ROUNDS),budget_revalidation_required_at_submission=True,
        whole_notebook_wall_reservation_seconds=3600,reservation_is_completion_forecast=False,
        preprocessing='gray_background',frozen_layers=[1,2],seed=0,max_epochs=2,learning_rate=.0004,
        noise_levels=[0.,.68,.74,.8,.86,.92],noise_seed=42,kwta=8,inhibition_radius=1,stdp_use_stabilizer=False,
        SG=dict(optimizer='Adam',learning_rate=.0004,surrogate_slope=10.,gradient_clip_norm=1.,weight_decay=0.,
            teacher='bias-free regional temporal classifier; training/diagnostic only, never Wang input'),
        STDP=dict(rule='MultiWinnerLearning',ap=.0004,an=-.0003,kwta=8,radius=1,use_stabilizer=False),
        matched_input_protocol='One source presentation per epoch; class-balanced six-condition cycle; same masks/order for each arm; arm order alternates; incomplete pair not counted',
        diagnostic_scope='Same external clean fit-TRAIN Ridge/readout, full held-out TRAIN validation; no teacher-head nomination',
        expected_visual_train_sources=1122,train_source_split_seed=0,validation_source_fraction=.2,
        snn_training=True,human_data_uploaded=False,human_fit_accepted=False,test_selection=False,
        learning_rules_biologically_equivalent=False,wang_simulated=False,human_fitting=False,
        no_cpu_fallback=True,no_automatic_retry=True,no_automatic_next_stage=True)
    header='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(source).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'
    code=header+execution();ast.parse(code)
    import nbformat
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        '# Paired Conv3 SG / class-modulated STDP pilot\nSame original physical K3 parent, saved thresholds, frozen Conv1/2, matched TRAIN inputs. Two epochs maximum, one-hour total including saves. No TEST/human nomination or implied human-fit success.'),
        nbformat.v4.new_code_cell(code)],metadata={'kernelspec':{'display_name':'Python3','language':'python','name':'python3'}})
    path=directory/'paired_pilot.ipynb';nbformat.write(notebook,path);nbformat.validate(notebook)
    if path.stat().st_size>950000:raise ValueError('Embedded immutable pilot notebook exceeds source-size limit')
    job['notebook_sha256']=sha(path);write(directory/'job-spec.json',job)
    from tools.prepare_t4_vision_retry import GPU_IMAGE
    write(directory/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',
        is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaT4',
        dataset_sources=[f"{p['owner']}/{name}" for name,p in INPUTS.items()],kernel_sources=[],competition_sources=[],
        docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    out=dict(schema='parallel_vision_jobs_v1',stage='research_paired_sg_stdp_pilot',run_id=run_id,round_id=PHASE,
        jobs=[job],source_manifests={'3':manifest},vendor_provenance=provenance,human_fit_accepted=False)
    write(target/'jobs_manifest.json',out)
    write(work/'preparation.json',dict(status='prepared_not_submitted',account=ACCOUNT,profile=PROFILE,task='3class',
        physical_parent=parent,source_bundle_sha256=sha(bundle),wall_cap_seconds=budget,prior_scoped_seconds=used,
        phase_budget_authorization=authorization,max_epochs=2,snn_training_started=False,human_fit_started=False,
        criterion='Two completed arms require all paired epochs and common held-out TRAIN diagnostics; partial remains partial'))
    return dict(jobs=str((target/'jobs_manifest.json').resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part',required=True);parser.add_argument('--approval-sha256',required=True)
    for name in ('physical-capsule','activation-metadata','qualification-proof','approval'):parser.add_argument('--'+name,type=Path,required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
