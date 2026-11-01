"""Private GPU search of intrinsic Wang parameters with the original SNN fixed."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile,zlib
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from behavioral.pilot.protocol import contrast
from behavioral.research.intrinsic_plan import make_search_plan
from decision.tunable_validation import source_hashes
from tools.build_human_pilot import source_bundle,notebook_code,isolated_import_check
from tools.build_wang_jobs import PACKAGES,REFERENCE_SHA256
from tools.prepare_t4_vision_retry import GPU_IMAGE


def retained_empty_failure_log(inventory,state_root):
    """Bind an empty terminal listing to its retained log, without claiming no worker files existed."""
    if (inventory.get('session_status')!='ERROR' or inventory.get('status')!='no_outputs'
            or inventory.get('listing_stale') is not False or inventory.get('errors')!=[]
            or inventory.get('files')!=[] or inventory.get('currently_published_files')!=0
            or inventory.get('available_files')!=0 or inventory.get('downloaded_files')!=0):
        return None
    log=inventory.get('log_backup',{})
    if log.get('source')!='published_log' or not log.get('sha256') or not log.get('local_path'):
        return None
    path=Path(log['local_path']).resolve()
    if not path.is_relative_to(Path(state_root).resolve()) or not path.is_file() or sha(path)!=log['sha256']:
        return None
    return path.read_text(encoding='utf-8')


def empty_bootstrap_failure(inventory,state_root):
    """Identify the historical logged pre-cell failure; retain full budget cost."""
    text=retained_empty_failure_log(inventory,state_root)
    return text is not None and 'No kernel name found in notebook and no override provided.' in text


def previous_costs(round_id,account):
    used=0.;attempts=[]
    for path in (ROOT/'dist/kaggle_parallel_vision').glob(round_id+'-*/jobs_manifest.json'):
        manifest=read(path);state_path=ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        if not state_path.exists():continue
        state=read(state_path)
        for job in manifest['jobs']:
            previous=state.get('jobs',{}).get(job['job'],{})
            if job['account']!=account or previous.get('version_number') is None:continue
            if previous.get('ref')!=job['kernel_slug'] or previous.get('status') not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):
                raise ValueError('Previous round job is still active or has unknown identity')
            inventory=read(state_path.parent/'artifact_inventory'/(job['job']+'.json'))
            if inventory.get('ref')!=job['kernel_slug'] or inventory.get('version_number')!=previous['version_number']:
                raise ValueError('Previous round output identity differs')
            empty=previous['status']=='ERROR' and empty_bootstrap_failure(inventory,state_path.parent)
            empty_terminal=previous['status']=='ERROR' and retained_empty_failure_log(inventory,state_path.parent) is not None
            if not inventory.get('backup_complete') and not empty_terminal:
                raise ValueError('Previous round outputs are not completely preserved')
            entry=next((item for item in inventory['files'] if item['name']=='remote_job_manifest.json'),None)
            if entry is None:
                if previous['status'] not in ('ERROR','CANCEL_ACKNOWLEDGED'):raise ValueError('A completed job lacks its runtime evidence')
                elapsed=None
            else:
                remote_path=Path(entry['local_path'])
                if sha(remote_path)!=entry['sha256']:raise ValueError('Previous runtime evidence changed')
                elapsed=read(remote_path).get('notebook_wall_seconds')
            conservative=elapsed is None
            elapsed=float(job['wall_seconds'] if conservative else elapsed);used+=elapsed
            attempts.append(dict(ref=job['kernel_slug'],version=previous['version_number'],wall_seconds=elapsed,conservative_full_budget=conservative,status=previous['status'],
                empty_bootstrap_failure=empty,empty_terminal_publication=empty_terminal,
                publication_limitation=('No published worker files; hash-verified published log proves failure before notebook cells.' if empty else
                    'No worker files exposed by exact terminal listing; published log retained. Full notebook limit charged because worker timing is unavailable.' if empty_terminal else None)))
    return used,attempts


def build(round_id,part,proposals,selection_root,human_root,cpu_gate,variant='core_runtime_v1'):
    if variant=='extended_runtime_v2':
        from behavioral.research.extended_plan import make_search_plan
        from decision.extended_validation import source_hashes
        plan_file='behavioral/research/extended_plan.py'
    elif variant=='core_runtime_v1':
        from behavioral.research.intrinsic_plan import make_search_plan
        from decision.tunable_validation import source_hashes
        plan_file='behavioral/research/intrinsic_plan.py'
    else:raise ValueError('Unknown circuit variant')
    proposals,selection_root,human_root,cpu_gate=map(Path,(proposals,selection_root,human_root,cpu_gate))
    proposed=read(proposals);gate=read(cpu_gate/'report.json')
    sets=proposed.get('candidates_by_task') or {task:proposed['candidates'] for task in ('3class','4class')}
    if set(sets)!={'3class','4class'}:raise ValueError('Both task-specific candidate sets are required')
    if proposed.get('circuit_variant',variant)!=variant:raise ValueError('Proposal and execution circuit variants differ')
    if not gate['passed'] or gate['source_hashes']!=source_hashes():raise ValueError('Missing/current intrinsic CPU numerical proof')
    if any(not candidates or len(candidates)>5 for candidates in sets.values()):raise ValueError('One to five circuit candidates required per task')
    costs={account:previous_costs(round_id,account) for account in ('yasharrs','yasharrshahir')}
    if any(14400-used<900 for used,attempts in costs.values()):raise ValueError('Insufficient round budget before preparing new files')
    run_id=round_id+'-'+part;prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError(prepared)
    prepared.mkdir(parents=True);root=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    jobs=[];sources={};boot,execute=notebook_code()
    execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
    for k,account,profile in ((3,'yasharrs','yasharrs'),(4,'yasharrshahir','personal')):
        used,attempts=costs[account];budget=min(3600,int(14400-used))
        if budget<900:raise ValueError('Four-hour account budget has insufficient remaining time')
        task=f'{k}class';candidates=sets[task];selection_path=selection_root/task/'refined/comparison.json';selection=read(selection_path)
        if selection['status']!='complete' or selection['calibration_status']!='converged':raise ValueError('Prior input setting must be converged and locked')
        if selection['binding']['cohort_sha256']!=sha(human_root/'cohort.json') or selection['binding']['trials_sha256']!=sha(human_root/'trials.csv'):raise ValueError('Human source selection differs')
        data,model,frozen=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        setting=selection['nominees'][0]['setting'];plan=make_search_plan(data,task,candidates,setting)
        key='regional_sum' if model.representation=='regional_sum' else 'global_sum';train=model.transform(data['arrays'][key]['train_clean'])
        bound=float(contrast(train,setting['contrast']).max()*model.gain_hz(setting['gain'])*.0001)
        if bound>1:raise ValueError('Input generator probability outside domain')
        raw,source=source_bundle(k)
        with zipfile.ZipFile(io.BytesIO(raw)) as a:
            files={name:a.read(name) for name in a.namelist() if name!='source_manifest.json' and not name.startswith('validation_evidence/timed/')}
        for name in ('behavioral/research/__init__.py','behavioral/research/intrinsic_plan.py','behavioral/research/intrinsic_gpu.py',plan_file):files[name]=(ROOT/name).read_bytes()
        files['validation_evidence/tunable/report.json']=(cpu_gate/'report.json').read_bytes()
        for spec in gate['cases'][str(k)]['files'].values():
            path=cpu_gate/spec['path']
            if sha(path)!=spec['sha256']:raise ValueError('Intrinsic fixture changed')
            files['validation_evidence/tunable/'+spec['path']]=path.read_bytes()
        source.update(files={name:hashlib.sha256(value).hexdigest() for name,value in sorted(files.items())},
            gpu_validation_scope='parameterized full-size two-replica replay/default/dense/isolation gate',
            tunable_cpu_gate_sha256=sha(cpu_gate/'report.json'))
        memory=io.BytesIO()
        with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as a:
            for name,value in sorted(files.items()):a.writestr(name,value)
            a.writestr('source_manifest.json',json.dumps(source,sort_keys=True))
        raw=memory.getvalue();bundle=prepared/f'source_K{k}.zip';bundle.write_bytes(raw);sources[str(k)]=source
        isolated_import_check(raw,prepared/f'isolated_import_K{k}',extra_modules=('behavioral.research.intrinsic_gpu',
            'behavioral.research.extended_plan' if variant=='extended_runtime_v2' else 'behavioral.research.intrinsic_plan',
            'decision.extended_validation' if variant=='extended_runtime_v2' else 'decision.tunable_validation'))
        name=f'wang-fit-{k}c-{part}';folder=prepared/name;folder.mkdir();slug=f'{account}/{name}-{round_id}'
        job=dict(job=name,n_choices=k,account=account,profile=profile,tasks=[task],profiles=['v31_reference'],run_id=run_id,round_id=round_id,
            stage='research_wang_intrinsic',comparison_stage='wang_intrinsic_search',pilot_stage='intrinsic_search',circuit_variant=variant,
            directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions={},
            expected_checkpoint_sha256={task:frozen['checkpoint_sha256']},regional_source=frozen['regional_source'],model_source=frozen['model_source'],
            bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),original_reference_sha256=REFERENCE_SHA256,seed=1729,packages=PACKAGES,
            wall_seconds=budget,round_account_budget_seconds=14400,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
            gpu_required=True,requested_machine_shape='NvidiaTeslaP100',scientific_preflight=dict(eligible=True),
            cohort_sha256=sha(human_root/'cohort.json'),selection_sha256=sha(selection_path),proposal_sha256=sha(proposals),
            plan_builder_sha256=sha(ROOT/plan_file),native_plan=plan,
            clean_train_probability_bounds={setting['id']:bound},operation='wang_intrinsic_search',family='Wang w_plus / inhibition / NMDA / background'+(' / selective recurrence / E membrane tau' if variant=='extended_runtime_v2' else ''),
            snn_training=False,human_data_uploaded=False,recurrent_fitting=True,local_observation_fitting=True)
        compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
        header='import json,zlib,base64\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\nBUNDLE_BASE64='+repr(base64.b64encode(raw).decode())+'\n'
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f'# Intrinsic Wang fitting / {k} choices\nFull 20×2000 circuits. Original SNN and clean-TRAIN connector fixed. Actual recurrent weight, inhibition, NMDA decay and background rates vary. Human rows remain local. Every circuit candidate has background/equal/rotating controls.'),
            nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'wang_intrinsic.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook exceeds source cap')
        job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],
            kernel_sources=[frozen['regional_source']['ref']+'/1',frozen['model_source']['ref']+'/1'],machine_shape='NvidiaTeslaP100',
            docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_wang_intrinsic',run_id=run_id,round_id=round_id,
        jobs=jobs,source_manifests=sources,human_outcomes_uploaded=False,base_run=BASE_RUN))
    write(root/'study_inputs.json',dict(schema='intrinsic_wang_search_inputs_v1',proposals=str(proposals.resolve()),proposal_sha256=sha(proposals),
        human_root=str(human_root.resolve()),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),cpu_gate=str(cpu_gate.resolve())))
    return dict(jobs=str(manifest.resolve()),state=str((root/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('round-id','part'):p.add_argument('--'+key,required=True)
    for key in ('proposals','selection-root','human-root','cpu-gate'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--variant',choices=('core_runtime_v1','extended_runtime_v2'),default='core_runtime_v1')
    a=p.parse_args();print(json.dumps(build(a.round_id,a.part,a.proposals,a.selection_root,a.human_root,a.cpu_gate,a.variant),indent=2))
