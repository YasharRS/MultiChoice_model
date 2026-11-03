"""Prepare, never submit, a small actual-native 2D connector/input search."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import lzma
import shutil
import time

import nbformat
import numpy as np
from scipy.stats import qmc

from tools.build_class_mix_image_jobs import assemble,read,sha,bind,BOOT,ROOT,BASE,PROTOCOL
from tools.class_mix_step_sources import worker,validation,collector,controller
from tools.kaggle_parallel_vision import write_json
from bridge.class_mix_step_capsule import EvidenceCapsule,step_matrix
from behavioral.research.class_mix_step_plan import make_plan,BACKEND

DESIGN=ROOT/'research/CLASS_MIX_NATIVE_STEP_SEARCH_20261103_v29.json'
OLD=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-class-mix-20261103t193209z/jobs_manifest.json'


def initial_points():
    unit=qmc.Sobol(2,scramble=True,seed=0).random_base2(2)[:3]
    return [dict(point_index=i,unit_point=p.tolist(),strength=float(1.+2.5*p[0]),
                 contrast=float(.0625+(.5-.0625)*p[1])) for i,p in enumerate(unit)]


def build(stamp):
    cpu,tick=time.process_time(),time.monotonic()
    if DESIGN.exists():raise FileExistsError('Preserve the prospective native-search design')
    diagnosis=BASE/'class_mix_native_link_TRAIN_review_02.json'
    diagnosed=read(diagnosis)
    if (diagnosed['status']!='verified' or diagnosed['models_fitted']
            or diagnosed['held_human_outcomes_read']):raise ValueError('Independent ownTRAIN link diagnosis required')
    for fn,name in ((worker,'behavioral/research/class_mix_step_gpu.py'),
                    (validation,'behavioral/research/class_mix_step_validation.py'),
                    (collector,'tools/collect_class_mix_step_images.py'),
                    (controller,'tools/monitor_class_mix_step_images.py')):
        if (ROOT/name).read_bytes()!=fn(ROOT):raise ValueError('Retained native physics/review derivation differs')
    old=read(OLD);parent=old['jobs'][0]
    old_design=read(ROOT/'research/POST_RELU_CLASS_MIX_NATIVE_20261103_v29.json')
    source0=read(BASE/'class_mix_native_choice_screen_01.json')
    ids=source0['image_indices'];protocol=read(PROTOCOL)
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    if fold['train_signature']!=source0['original_ownTRAIN_signature']:raise ValueError('Original ownTRAIN owner changed')
    run='20261031t201300z-mix-native-search-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite an existing preparation')
    # Source ZIP, three complete source inventories/outputs, extracted source,
    # temporary API staging and a512MiB save reserve; quota is checked separately.
    required=Path(parent['bundle_path']).stat().st_size*5+3*128*1024**2+512*1024**2
    free=shutil.disk_usage(ROOT).free
    if free<required:raise OSError('Insufficient preservation forecast; do not launch')
    target.mkdir(parents=True);work.mkdir(parents=True)
    extra={};points=initial_points();source_matrix_root=Path(parent['evidence_origin_manifest']).parent
    original_manifest=read(source_matrix_root/'manifest.json')
    original_matrix=np.load(source_matrix_root/original_manifest['matrix_path'],allow_pickle=False)
    for point in points:
        name='class_mix_step_evidence_p'+str(point['point_index']);folder=target/name;folder.mkdir()
        matrix_path=folder/'matrix.npy';np.save(matrix_path,step_matrix(original_matrix,point['strength']),allow_pickle=False)
        cap=dict(schema='human_ownTRAIN_post_ReLU_native_step_v29',task='4class',context='source_0',
            point_index=point['point_index'],strength=point['strength'],contrast=point['contrast'],
            learned_matrix_capsule_sha256=sha(source_matrix_root/'manifest.json'),matrix_sha256=sha(matrix_path),
            original_ownTRAIN_signature=fold['train_signature'],fixed_scale95=original_manifest['fixed_scale95'],
            upstream_visual_mapping_sha256=original_manifest['upstream_visual_mapping_sha256'],
            human_supervision_used=True,raw_human_records_included=False,human_response_targets_included=False,
            held_human_outcomes_used=False,SNN_training=False,native_effect_verified=False,
            frozen_intrinsic_Wang=True,probabilities_used_as_sensory_input=False,
            assumption='Global bounded step/contrast along one human-TRAIN mixing direction; actual native objective required.')
        write_json(folder/'manifest.json',cap)
        extra.update({name+'/'+p.name:p for p in folder.iterdir()})
    bundle=target/'source_4class.zip';portable=work/'4class_portable'
    source=assemble(parent,bundle,portable,extra);digest=sha(bundle)
    base_reference=old_design['jobs'][parent['job']]['reference']
    owner=dict(context='source_0',original_ownTRAIN_signature=fold['train_signature'])
    design=dict(schema='prospective_actual_native_class_mix_step_search_v29',
        registered_at=datetime.now(timezone.utc).isoformat(),status='registered_before_upload_and_native',
        hypothesis='The supervised evidence fraction was improved, but full Wang nearly hard-selects the early strongest input. Test a bounded matrix step and mean-preserving sensory contrast using actual native outcomes, not CPU probability loss.',
        independent_link_diagnosis=bind(diagnosis),negative_native_result=bind(ROOT/'research/POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json'),
        protocol=bind(PROTOCOL),cached_K4_reference_R10_bank=old_design['cached_K4_reference_R10_bank'],
        cached_M1_R3_bank=source0['native_bank'],reference_candidate=base_reference,
        human_TRAIN_signature=fold['train_signature'],pilot_TRAIN_signature=source0['pilot_TRAIN_signature'],
        image_indices=ids,pilot_sources=40,pilot_images=200,people=20,human_rows=4000,actual_repeats=3,
        new_native_paths_planned=1800,initial_points=points,
        formula='v=e@(I+eta*(M-I)); e_new=c*v+(1-c)*mean_classes(v); rate=320*e_new/unchanged cleanvisualTRAINq95',
        optimization=dict(parameters=['class_mix_strength','contrast'],bounds=[[1.,3.5],[.0625,.5]],
            initial='First3of4scrambledSobol2Dpoints,seed0; no outcome-adaptive initial point.',
            next='Native observations only; constrained noise-aware GP after independent scoring. No source0 outcomes imported into other contexts. CPU fractions never become native results.',
            objective='Originalv29J=(Jchoice+Jtime+JC)/3, unchanged ownTRAIN human-human scales. First enforce unchanged native choice/control feasibility. No fictitious joint score for guard failures or invalid observers.',
            constraints=['choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction'],
            nonworse_tolerance=1e-12,history_identity='This fixed human-TRAIN mixing direction, task/owner/support/seed/readout only; reference and M1 anchors explicitly declared, no unrelated histories.',
            no_automatic_unchanged_retries=True),
        observer_policy='Only native/control/choice-qualified points receive matched same-support reference/candidate M1/time calibration. All original endpoint margins and reporting freedom unchanged. No held scoring in this pilot.',
        source0_only=True,held_outcomes_used=False,raw_humans_uploaded=False,SNN_training=False,
        intrinsic_Wang_changed=False,final_R10_confirmation=False,best_replaced=False,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,jobs={},
        prior_GPU_costs=bind(BASE/'account_costs_after_class_mix_native_01.json'),
        prior_local_costs=bind(BASE/'class_mix_link_diagnosis_costs_02.json'))
    boot=BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.class_mix_step_gpu')
    boot=boot.replace("'brian2cuda==1.0b1'","'brian2cuda==1.0b1','filelock==3.20.0'")
    jobs=[]
    for point,(account,profile) in zip(points,(('yasharrshahir','personal'),('ibrainbytes','ibrainbytes'),('barekati77','barekati77'))):
        i=point['point_index'];capname='class_mix_step_evidence_p'+str(i)
        cap=EvidenceCapsule(portable/capname,sha(target/capname/'manifest.json'),'4class',parent['expected_checkpoint_sha256']['4class'])
        plan=make_plan(cap,base_reference,owner,ids,i)
        name='wang-mixopt-4c-p'+str(i);directory=target/name;directory.mkdir()
        spec=dict(reference=base_reference,owner=owner,image_indices=ids,point_index=i)
        design['jobs'][name]=spec
        job=deepcopy(parent)
        for key in list(job):
            if key.startswith('current_'):job[key]=False
        for key in ('notebook_sha256','class_mix_design','private_patch_input','private_patch_path','bundle_assembly','prior_gpu_attempts'):
            job.pop(key,None)
        job.update(job=name,account=account,profile=profile,directory=str(directory),
            kernel_slug=account+'/'+name+'-'+stamp,run_id=run,
            stage='research_actual_native_class_mix_step_search',
            family='Frozen SNN / human-TRAIN mixing direction / full Wang native step-and-contrast optimization',
            operation='outcome_independent_native_optimizer_initial',native_plan=plan,
            current_class_mix_step_v29=True,native_execution=BACKEND,required_GPU_workers=2,
            recurrent_fitting=False,human_supervised_connector=True,snn_training=False,human_fitting=False,human_data_uploaded=False,
            class_mix_step_design=spec,circuit_variant='nmda_conductance_runtime_v29',changed_parameters=[],
            varied_sensory_parameters=['class_mix_strength','contrast'],bundle_path=str(bundle),bundle_sha256=digest,
            bundle_input=dict(ref=account+'/wang-mixopt-source-'+digest[:12],file_name='mixopt_source.bin',version=1,sha256=digest,is_private=True),
            evidence_capsule=dict(relative_directory=capname,manifest_sha256=sha(target/capname/'manifest.json')),
            evidence_origin_manifest=str(portable/capname/'manifest.json'),
            source_manifest_sha256=hashlib.sha256(json.dumps(source,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            prior_GPU_cost_ledger=design['prior_GPU_costs'],wall_seconds=43200,
            software_notebook_cap_seconds=None,no_automatic_retry=False,no_automatic_next_stage=True)
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        literal=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=boot.replace('JOB_LITERAL',repr(literal));ast.parse(code)
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
            '# Actual full-Wang connector/input optimization\nOne ownTRAIN Sobol initial point; full2000neurons, pairedR3. Explicit human-trained bridge, no SNN training, no raw humans uploaded, no final fit claim.'),nbformat.v4.new_code_cell(code)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'native_mix_step.ipynb';nbformat.write(notebook,path)
        job['notebook_sha256']=sha(path);write_json(directory/'job-spec.json',job)
        metadata=read(Path(parent['directory'])/'kernel-metadata.json')
        metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
            dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],
            is_private=True,enable_gpu=True,machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',metadata);jobs.append(job)
    scientific=['bridge/class_mix_step_capsule.py','behavioral/research/class_mix_step_plan.py',
        'behavioral/research/class_mix_step_gpu.py','behavioral/research/class_mix_step_validation.py',
        'tools/class_mix_step_sources.py','tools/build_class_mix_step_jobs.py','tools/collect_class_mix_step_images.py',
        'tools/preflight_class_mix_step_images.py']
    design['source_sha256']={n:sha(ROOT/n) for n in scientific};write_json(DESIGN,design)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,stage='research_actual_native_class_mix_step_search',jobs=jobs))
    result=dict(status='prepared_not_submitted',jobs_manifest=bind(manifest),state=str(work/'deployment.json'),
        registration=bind(DESIGN),native_paths_planned=1800,canonical_batches=[len(j['native_plan']['batches']) for j in jobs],
        required_bytes=required,free_before_bytes=free,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,new_human_fits=0,goal_complete=False)
    write_json(work/'preparation.json',result);print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',default=datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%Sz'))
    build(p.parse_args().stamp)
