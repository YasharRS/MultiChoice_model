"""Locked K3 confirmation: only unmeasured components plus constant-mean20Hz-scale control.

No parameter refit or human outer-held outcome is read in this preparation.
"""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse,ast,base64,json,lzma,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.log_gain_native_api import BASE,DESIGN,PARENT,read,sha,bind
from tools.log_gain_native_sources import materialize
from tools.build_population_gain_jobs import pack
from tools.build_nmda_charge_image_jobs import BOOT,GPU_IMAGE
from tools.build_v30_native_image_jobs import WEIGHTS
from tools.kaggle_parallel_vision import write_json
from behavioral.research.log_gain_confirmation_plan import load_capsule,make_plan


def build(stamp,quota):
    tick,cpu=time.monotonic(),time.process_time()
    if DESIGN.exists():raise FileExistsError('Preserve confirmation registration')
    materialize(ROOT)
    reviewpath=BASE/'log_population_gain_TRAIN_review_01.json';proof=read(reviewpath)
    equalpath=BASE/'log_gain_equal_path_review_01.json';equal=read(equalpath)
    fit=read(proof['producer']['path'])
    if (proof['status']!='verified' or not proof['summary']['eligible_for_native_confirmation']
            or equal['status']!='verified' or not equal['readiness_check_pass']
            or fit['full_pilot_TRAIN_fit']['alpha']!=1.
            or any(r['fit']['alpha']!=1. for r in fit['folds'])):
        raise ValueError('Exact independently reviewed alpha1 and equal-R3 readiness required')
    if proof['producer']!=bind(proof['producer']['path']):raise ValueError('Locked learned mass changed')
    audit=read(BASE/'population_gain_cache_audit_01.json')
    # The preceding complete metadata audit bounds the current matching head.
    if any(r['task']=='3class' and r['effective_gain']==20. for r in audit['matches']):
        raise ValueError('A matching gain20 cache exists; inspect/reuse before new job')
    parent=next(j for j in read(PARENT)['jobs'] if j['tasks']==['3class'] and j['population_gain_design']['gain_fraction']==.5)
    old=parent['population_gain_design'];caproot=Path(parent['evidence_origin_manifest']).parent
    capsule=load_capsule(caproot,parent['evidence_capsule']['manifest_sha256'],'3class',parent['expected_checkpoint_sha256']['3class'])
    protocol_spec=read(proof['registration']['path'])['parent_policy'];policy=read(protocol_spec['path'])
    protocol=read(policy['protocol']['path']);fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    if fold['train_signature']!=old['owner']['original_ownTRAIN_signature']:raise ValueError('Owner differs')
    full=[i for i,row in enumerate(capsule.samples['test_noisy']) if row['source_id'] in set(fold['train_ids'])]
    cached=old['image_indices'];remaining=sorted(set(full)-set(cached))
    if len(full)!=420 or len(cached)!=150 or len(remaining)!=270 or set(cached)&set(remaining):raise ValueError('Only missing fullTRAIN coverage may run')
    roles=[('yasharrs','yasharrs',.5,remaining),('yshahir','yshahir',2.,remaining),('aahm18766','aahm18766',1.25,full)]
    quotas=read(quota)
    for account,profile,fraction,ids in roles:
        q=quotas[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<1.5 or not 0<=age<600:
            raise ValueError('Fresh actual quota and conservative90minute operational allowance required')
    plans=[make_plan(capsule,'3class',old['reference'],old['base'],old['owner'],ids,fraction) for _,_,fraction,ids in roles]
    run='goal30-log-gain-confirmation-'+stamp
    target,work=ROOT/'dist/kaggle_parallel_vision'/run,ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Reconcile prior preparation/submission')
    required=Path(parent['bundle_path']).stat().st_size*5+sum(len(p['batches']) for p in plans)*3*1024**2+150*1024**2+512*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<required:raise OSError('Complete source/raw outputs/collector/save reserve exceeds free storage')
    target.mkdir(parents=True);work.mkdir(parents=True)
    spec=read(BASE/'recurrence_image_inputs_02/preparation.json')['tasks']['3class'];bundle=pack(spec,'3class',target,work)
    design=dict(schema='locked_log_gain_K3_full_ownTRAIN_native_confirmation_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_new_native_paths',goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261104_v30.json'),
        pilot_TRAIN_review=bind(reviewpath),equal_R3_review=bind(equalpath),policy=proof['registration'],
        protocol=policy['protocol'],parent_manifest=bind(PARENT),jobs={},
        full_TRAIN_image_indices=full,cached_pilot_image_indices=cached,new_component_image_indices=remaining,
        locked_alpha=1.,law='Equalprobability common sensorygain fractions .5 and2,geometriccenter1,arithmeticmean1.25.',
        contrast_and_head='Unchanged humanTRAIN K3head80dac,contrast.25,gain16base,50--1050ms; all circuit/recurrent/readoutparameters unchanged.',
        constant_mean_control='Fraction1.25,actualgain20 on every image; separates a mean-increase explanation from variable-gain mixture benefit.',
        actual_path_fairness='Primary native-choice confirmation uses exactlyone actual selectedgain trajectory per image/repeat per original fixed SHA256 lottery. Candidate/ref/constantmean each R3,450pilot+810remaining actualpaths. Analyticcomponentmarginal is secondary; not extra repetitions or matchedprecision claim.',
        locked_draw_policy=read(equal['producer']['path'])['registration'],
        evaluation='No new tuning: independently compare full420source0TRAIN and disjoint270new-image complement. All five original choice/bias/tie/timeout guards and>=5%originalchoicegain on fullandcomplement before promotion. FixedR3 MonteCarlo remainslimited,notfinalR10.',
        component_reuse='Reuse alreadyverified .5/2 pilot450paths each; do not duplicate those exact trajectories. Reference1260R3 paths alreadycached.',
        new_actual_paths=2880,reused_low_high_paths=900,reused_reference_paths=1260,
        uncertainty='FiniteR3/pairedstreams; no unbiased wholepipeline/head validation or persistence identification. Originalouterheldhumanoutcomes excluded.',
        before_time_confidence='Do not rescue failed choice/omission guards with observer refits. Equal observer freedom only if choices qualify.',
        prior_GPU_costs=bind(BASE/'account_costs_after_population_gain_01.json'),prior_numeric_costs=bind(BASE/'population_local_costs_01.json'),
        new_SNN_training=False,new_connector_training=False,raw_human_upload=False,new_observer_fits=0,
        best_replaced=False,human_fit_accepted=False,goal_complete=False)
    jobs=[]
    for (account,profile,fraction,ids),plan in zip(roles,plans):
        name='wang-lg'+str(fraction).replace('.','p')+'-3c';directory=target/name;directory.mkdir()
        job=deepcopy(parent)
        for key in list(job):
            if key.startswith('current_') or key in ('population_gain_design','notebook_sha256'):job.pop(key,None)
        program=dict(task='3class',account=account,profile=profile,gain_fraction=fraction,
            reference=old['reference'],base=old['base'],owner=old['owner'],image_indices=ids)
        digest=sha(bundle['bundle'])
        job.update(job=name,account=account,profile=profile,directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,
            run_id=run,stage='research_Goal30_locked_log_gain_confirmation',family='Locked K3 loggain or constantmean fullTRAIN control',
            operation='locked_log_gain_native_confirmation',bundle_path=str(bundle['bundle']),bundle_sha256=digest,
            bundle_input=dict(ref=account+'/wang-lg-source-3c-'+digest[:12],file_name='wang_log_gain.bin',version=1,sha256=digest,is_private=True),
            source_manifest_sha256=sha(bundle['portable']/'source_manifest.json'),
            evidence_origin_manifest=str(bundle['portable']/parent['evidence_capsule']['relative_directory']/'manifest.json'),
            native_plan=plan,native_execution=plan['native_execution'],required_GPU_workers=2,
            current_log_gain_confirmation_v30=True,log_gain_design=program,
            changed_parameters=['common_sensory_gain_fraction'],circuit_variant='log_gain_confirmation_default_circuit_v30',baseline_anchor=bundle['anchor'],
            recurrent_fitting=True,snn_training=False,human_data_uploaded=False,human_fitting=False,
            wall_seconds=43200,software_notebook_cap_seconds=None,expected_version_number=1,no_automatic_retry=False,no_automatic_next_stage=True)
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        code=BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.log_gain_confirmation_gpu').replace('validation_evidence/nmda_charge','validation_evidence/synaptic_precision')
        literal=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=code.replace('JOB_LITERAL',repr(literal));ast.parse(code)
        import nbformat
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Locked K3 native confirmation\nFull2000neurons,unchanged frozen SNN/head/circuit/readout. Variablegain versus constant arithmetic mean. Source0TRAIN only;no rawhumans.'),nbformat.v4.new_code_cell(code)],metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'log_gain.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
        write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job);design['jobs'][name]=program
    names=['tools/log_gain_native_sources.py','tools/build_log_gain_confirmation.py','tools/log_gain_native_api.py',
        'behavioral/research/log_gain_confirmation_plan.py','behavioral/research/log_gain_confirmation_gpu.py','behavioral/research/log_gain_confirmation_validation.py']
    design['source_sha256']={n:sha(ROOT/n) for n in names};write_json(DESIGN,design)
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage='research_Goal30_locked_log_gain_confirmation',jobs=jobs))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(work/'deployment.json'),registration=bind(DESIGN),
        input_weight_backup_root=str(WEIGHTS),quota_at_preparation=bind(quota),planned_actual_paths=2880,
        source_bundle=bind(bundle['bundle']),canonical_batches={j['job']:len(j['native_plan']['batches']) for j in jobs},
        storage_required_bytes=required,free_before_bytes=free,save_reserve_bytes=512*1024**2,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_GPU_submissions=0,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.quota);print(json.dumps(dict(status=r['status'],run=r['run_id'],new_paths=r['planned_actual_paths'])))
