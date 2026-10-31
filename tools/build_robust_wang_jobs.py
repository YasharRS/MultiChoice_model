"""Prepare a controlled new sensory-family round after the bounded intrinsic search."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile,zlib
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.connector_plan import make_plan
from decision.extended import ExtendedCircuit
from decision.extended_validation import source_hashes
from bridge.evidence_capsule import EvidenceCapsule
from tools.build_human_pilot import source_bundle,notebook_code,isolated_import_check
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.build_wang_jobs import PACKAGES,REFERENCE_SHA256
from tools.prepare_t4_vision_retry import GPU_IMAGE


def prior_circuits(comparison,task):
    rows=sorted((r for r in comparison['cases'] if r['task']==task),key=lambda r:r['aggregate']['total'])
    original=ExtendedCircuit();fallback=None
    for row in rows:
        candidate=ExtendedCircuit.from_dict(row['setting']['circuit'])
        if candidate!=original:fallback=candidate;break
    if fallback is None:raise ValueError('No measured distinct intrinsic circuit to compare')
    return original,fallback


def capsule_files(bank,task):
    bank=Path(bank);manifest=read(bank/'manifest.json')
    if manifest['status']!='prepared' or manifest['human_data_included'] or manifest['test_training']:raise ValueError('Invalid prepared sensory bank')
    manifest=json.loads(json.dumps(manifest));manifest['tasks']={task:manifest['tasks'][task]};files={}
    # Native workers consume schedules, not mapping weight matrices. Complete
    # mapper snapshots stay in the local recovery bank and are independently
    # used to reconstruct evidence after collection. Metadata/digests travel.
    for case in manifest['tasks'][task]['cases'].values():case['mapping_bytes_embedded']=False
    selection=bank/'visual_train_selection.json'
    if sha(selection)!=manifest['selection_sha256']:raise ValueError('Locked TRAIN selection changed')
    files['evidence_inputs/visual_train_selection.json']=selection.read_bytes()
    for case in manifest['tasks'][task]['cases'].values():
        model=bank/case['mapping_relative_path']
        if sha(model)!=case['mapping_sha256']:raise ValueError('Archived local mapping changed')
        paths={str(Path(case['mapping_relative_path']).with_suffix('.json')).replace('\\','/'):case['mapping_metadata_sha256']}
        paths.update({entry['relative_path']:entry['sha256'] for entry in case['splits'].values()})
        for relative,digest in paths.items():
            path=(bank/relative).resolve()
            if not path.is_relative_to(bank.resolve()) or sha(path)!=digest:raise ValueError('Sensory capsule file changed or escaped')
            files['evidence_inputs/'+relative]=path.read_bytes()
    files['evidence_inputs/manifest.json']=json.dumps(manifest,sort_keys=True).encode()
    return files


def validate_bank_round(bank,round_id,source_round):
    manifest=read(Path(bank)/'manifest.json')
    if manifest.get('sensory_family')=='frozen_gray_activation':
        if manifest['round_id']!=round_id:raise ValueError('Activation TRAIN bank belongs to another round')
        for kind in ('train','test'):
            proof=Path(manifest['activation_'+kind+'_proof'])
            if sha(proof)!=manifest['activation_'+kind+'_proof_sha256'] or read(proof)['status']!='verified':raise ValueError('Activation feature proof changed or is incomplete')
    elif manifest['round_id']!=source_round:raise ValueError('TRAIN evidence comes from another round')
    return manifest


def fixed_sensory(proposed,task,previous,manifest):
    old={key:previous[key] for key in ('gain','contrast','window_ms')}
    if manifest.get('sensory_family')!='frozen_gray_activation':return old
    path=proposed.get('sensory_control_spec_path')
    if not path or sha(path)!=proposed['sensory_control_spec_sha256']:raise ValueError('Locked activation sensory controls changed')
    spec=read(path)
    if spec['parameters_fitted'] or spec['tasks']!=proposed['fixed_sensory_settings'] or spec['evidence_manifest_sha256']!=proposed['evidence_manifest_sha256']:raise ValueError('Sensory controls were fitted or altered')
    setting=spec['tasks'][task]
    if setting['evidence_case']!=proposed['fixed_evidence_case'][task]:raise ValueError('Fixed activation case differs')
    return {key:setting[key] for key in old}


def account_assignments(accounts=None):
    profiles=dict(yasharrs='yasharrs',yasharrshahir='personal',yshahir='yshahir',thisisyrs='thisisyrs')
    accounts=accounts if accounts is not None else {'3class':'yasharrs','4class':'yasharrshahir'}
    if set(accounts)!={'3class','4class'} or any(a not in profiles for a in accounts.values()):
        raise ValueError('Both tasks need explicit configured isolated accounts')
    if len(set(accounts.values()))!=2:raise ValueError('Separate accounts avoid sharing an unreserved stage budget')
    return [(k,accounts[f'{k}class'],profiles[accounts[f'{k}class']]) for k in (3,4)]


def build(round_id,source_round,bank,intrinsic_comparison,human_root,cpu_gate,proposals=None,part='robust-s1',private_bundle_inputs=False,accounts=None):
    assignments=account_assignments(accounts)
    bank,intrinsic_comparison,human_root,cpu_gate=map(Path,(bank,intrinsic_comparison,human_root,cpu_gate))
    parent=ROOT.parent/'work/iterative_human_fit'/source_round;controller=read(parent/'bayesian_controller.json')
    if controller['status']!='needs_scientific_review':raise ValueError('Do not overlap the bounded intrinsic search or restart a failed controller')
    comparison=read(intrinsic_comparison)
    if comparison['round_id']!=source_round or comparison['parts']!=controller['history']:raise ValueError('Final measured intrinsic history is required')
    for task,entry in comparison['tasks'].items():
        if all(entry['within_human_bounds'].values()) and entry['better_than_null'] and entry['better_than_original']:
            raise ValueError('A promising existing model needs full confirmation before another sensory-family screen')
        for key,name in (('cohort_sha256','cohort.json'),('trials_sha256','trials.csv')):
            if comparison['bindings'][task][key]!=sha(human_root/name):raise ValueError('Human comparator provenance differs')
    for p,digest in comparison['inputs'].items():
        if sha(p)!=digest:raise ValueError('Measured prior comparison changed')
    gate=read(cpu_gate/'report.json')
    if not gate['passed'] or gate['source_hashes']!=source_hashes():raise ValueError('Current full-size intrinsic CPU proof required')
    bank_manifest=validate_bank_round(bank,round_id,source_round)
    prior={account:previous_costs(source_round,account) for _,account,_ in assignments}
    current={account:previous_costs(round_id,account) for _,account,_ in assignments}
    proposed=None if proposals is None else read(proposals)
    joint=proposed is not None and proposed.get('schema')=='joint_wang_candidates_v1'
    if joint and not isinstance(proposed.get('input_search'),dict):
        raise ValueError('Joint/coupling preparation needs an explicit input-search specification')
    if proposed is not None and proposed.get('controlled_coupling'):
        if proposed.get('controlled_coupling_design')=='causal_train_v1':
            from tools.prepare_causal_coupling import candidates as causal_candidates
            expected={task:causal_candidates(EvidenceCapsule(bank,sha(bank/'manifest.json'),task,bank_manifest['tasks'][task]['checkpoint_sha256']),task) for task in ('3class','4class')}
        elif proposed.get('controlled_coupling_design') is None:
            from tools.prepare_coupling_ablation import candidates as coupling_candidates
            expected={task:coupling_candidates(task) for task in ('3class','4class')}
        else:raise ValueError('Unknown registered controlled-coupling design')
        if proposed.get('candidates_by_task')!=expected:
            raise ValueError('Controlled coupling differs from its registered matched contrast table')
    if proposed is not None:
        if proposed['schema'] not in ('capsule_intrinsic_candidates_v1','joint_wang_candidates_v1') or proposed['round_id']!=round_id or proposed['part']!=part or proposed['circuit_variant']!='extended_runtime_v2':raise ValueError('Intrinsic proposal identity differs')
        if proposed['evidence_manifest_sha256']!=sha(bank/'manifest.json'):raise ValueError('Intrinsic proposals refer to another fixed sensory bank')
        if set(proposed['candidates_by_task'])!={'3class','4class'}:raise ValueError('Both task-specific proposal sets required')
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Invalid immutable stage name')
    run_id=round_id+'-'+part;prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError('Inspect an existing preparation instead of rebuilding')
    prepared.mkdir(parents=True);work=ROOT.parent/'work/kaggle_parallel_vision'/run_id;jobs=[];sources={}
    boot,execute=notebook_code();execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
    offline_files={};offline_environment=None
    if proposed is not None and proposed.get('offline_wheelhouse'):
        from tools.prepare_causal_coupling import wheel_files,offline_execute
        offline_files,offline_environment=wheel_files(proposed);execute=offline_execute(execute)
    for k,account,profile in assignments:
        used,attempts=current[account];budget=min(3600,int(14400-used))
        if budget<900:raise ValueError('Insufficient remaining four-hour account budget')
        task=f'{k}class';files=capsule_files(bank,task);raw,source=source_bundle(k)
        files.update(offline_files)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            files.update({name:archive.read(name) for name in archive.namelist() if name!='source_manifest.json' and not name.startswith('validation_evidence/timed/')})
        for name in ('behavioral/research/__init__.py','behavioral/research/intrinsic_gpu.py','behavioral/research/intrinsic_plan.py',
            'behavioral/research/connector_gpu.py','behavioral/research/connector_plan.py'):files[name]=(ROOT/name).read_bytes()
        files['validation_evidence/tunable/report.json']=(cpu_gate/'report.json').read_bytes()
        for spec in gate['cases'][str(k)]['files'].values():
            path=cpu_gate/spec['path']
            if sha(path)!=spec['sha256']:raise ValueError('CPU fixture changed')
            files['validation_evidence/tunable/'+spec['path']]=path.read_bytes()
        source.update(files={name:hashlib.sha256(value).hexdigest() for name,value in sorted(files.items())},
            contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
            contains_spike_derived_class_evidence=True,tunable_cpu_gate_sha256=sha(cpu_gate/'report.json'))
        memory=io.BytesIO()
        with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,value in sorted(dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True).encode()}).items()):
                info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,value)
        raw=memory.getvalue();bundle=prepared/f'source_K{k}.zip';bundle.write_bytes(raw);sources[str(k)]=source
        # Linux wheel filenames are long; keep local validation below the
        # Windows legacy path limit without changing their signed filenames.
        isolated=prepared/(f'i{k}' if offline_environment is not None else f'isolated_import_K{k}')
        isolated_import_check(raw,isolated,extra_modules=('bridge.evidence_capsule','behavioral.research.connector_gpu','behavioral.research.connector_plan','decision.extended_validation'))
        portable=read(isolated/'evidence_inputs/manifest.json');checkpoint=portable['tasks'][task]['checkpoint_sha256']
        capsule=EvidenceCapsule(isolated/'evidence_inputs',sha(isolated/'evidence_inputs/manifest.json'),task,checkpoint)
        original,alternative=prior_circuits(comparison,task);setting=comparison['tasks'][task]['original']['setting']
        sensory={key:setting[key] for key in ('gain','contrast','window_ms')}
        if proposed is not None and not joint:sensory=fixed_sensory(proposed,task,setting,bank_manifest)
        elif proposed is None and bank_manifest.get('sensory_family')=='frozen_gray_activation':raise ValueError('Activation bank requires explicit fixed-input intrinsic proposals')
        if proposed is None:
            candidates=[dict(id='original-circuit',evidence_case='original',circuit=original.to_dict(),**sensory)]
            for name in sorted(c for c in capsule.cases if c!='original'):
                for label,circuit in (('default',original),('prior-circuit',alternative)):
                    candidates.append(dict(id=name+'-'+label,evidence_case=name,circuit=circuit.to_dict(),**sensory))
        else:
            candidates=proposed['candidates_by_task'][task]
            if not candidates:raise ValueError('No actual intrinsic candidates')
            for candidate in candidates:
                if joint:
                    from behavioral.research.joint_search import features,rate_constraint,BOUNDS
                    if proposed['search_bounds']!=BOUNDS.tolist():raise ValueError('Joint circuit trust region changed')
                    # A registered ablation is not a Bayesian acquisition.
                    # Its fixed gain2 control may lie outside that older GP
                    # proposal box; the exact contrast table above, original
                    # circuit check below and physical rate bound still apply.
                    if not proposed.get('controlled_coupling'):features(candidate,sorted(capsule.cases))
                    if not rate_constraint(capsule,candidate)['valid']:raise ValueError('Joint schedule outside its native rate domain')
                elif any(candidate[key]!=sensory[key] for key in sensory) or candidate['evidence_case']!=proposed['fixed_evidence_case'][task]:raise ValueError('Intrinsic experiment must keep sensory input fixed')
                ExtendedCircuit.from_dict(candidate['circuit'])
        if len(candidates)>5:raise ValueError('At most five controlled candidates fit one native screening notebook')
        plan=make_plan(capsule,task,candidates);name=f'wang-robust-{k}c' if proposed is None else f'wang-intrinsic-{k}c-{part}'
        if len(name+'-'+round_id)>50:name=f'wang-{k}c-{part}'
        if len(name+'-'+round_id)>50:name=f'wang-{k}c-'+part[:12]+'-'+hashlib.sha256(part.encode()).hexdigest()[:6]
        folder=prepared/name;folder.mkdir();slug=f'{account}/{name}-{round_id}'
        profiles=sorted({c.get('profile','v31_reference') for c in capsule.cases.values()})
        job=dict(job=name,n_choices=k,account=account,profile=profile,tasks=[task],profiles=profiles,run_id=run_id,round_id=round_id,
            source_round_id=source_round,stage='research_robust_wang',comparison_stage='robust_connector_search',pilot_stage='robust_connector_search',
            circuit_variant='extended_runtime_v2',sensory_kind='prepared_evidence_capsule',stimulus_envelope_ms=50+max(c['window_ms'] for c in candidates),
            directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions={},
            expected_checkpoint_sha256={task:checkpoint},evidence_capsule=dict(relative_directory='evidence_inputs',manifest_sha256=sha(isolated/'evidence_inputs/manifest.json')),
            evidence_origin_manifest=str((bank/'manifest.json').resolve()),evidence_origin_manifest_sha256=sha(bank/'manifest.json'),
            bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),original_reference_sha256=REFERENCE_SHA256,seed=1729,packages=PACKAGES,
            wall_seconds=budget,round_account_budget_seconds=14400,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
            previous_scientific_round_gpu_wall_seconds=prior[account][0],previous_scientific_round_attempts=prior[account][1],
            new_round_reason='New noisy-visual-TRAIN connector family; prior bounded intrinsic search did not meet human fit criteria' if proposed is None else 'Six actual intrinsic Wang parameters; robust TRAIN-selected sensory mapping/gain/contrast/window fixed',
            gpu_required=True,requested_machine_shape='NvidiaTeslaP100',scientific_preflight=dict(eligible=True),
            cohort_sha256=sha(human_root/'cohort.json'),intrinsic_comparison_sha256=sha(intrinsic_comparison),native_plan=plan,
            operation='robust_connector_native_screen',family='noisy-TRAIN spike evidence / full parameterized Wang',
            sensory_family=bank_manifest.get('sensory_family','reference_preprocessing'),sensory_parameters_fitted=False,
            snn_training=False,human_data_uploaded=False,recurrent_fitting=True,local_observation_fitting=True)
        if proposed is not None:job.update(proposal_sha256=sha(proposals),parameter_order=proposed['parameter_order'],search_bounds=proposed['search_bounds'],reference_scope='Original Wang circuit with the same new frozen sensory mapping; historical original-mapping comparison is separate')
        if joint:
            reference=proposed.get('reference_by_task',{}).get(task)
            if reference is None:
                reference=dict(id='original-circuit',evidence_case=bank_manifest['reference_case'],gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict(),mapping_sha256=capsule.cases[bank_manifest['reference_case']]['mapping_sha256'])
            job.update(stage='research_joint_wang',comparison_stage='joint_wang_search',operation='joint_wang_search',
                family='Joint input gain/contrast/duration and six full Wang parameters; frozen TRAIN connectors',
                sensory_parameters_fitted=True,joint_search=True,input_search=proposed['input_search'],joint_reference=reference,
                reference_scope='Preserved previous global temporal connector and original Wang, with independently profiled causal readout',
                new_round_reason='Previous fixed-input intrinsic search failed. New phase jointly tests TRAIN-locked connector hypotheses, input dynamics and a responsive local Wang parameter region; all preceding account costs retained.')
            previous_round=bank_manifest.get('source_round_id')
            if previous_round and previous_round!=source_round:
                cost,history=previous_costs(previous_round,account)
                job['intervening_scientific_round']=dict(round_id=previous_round,gpu_wall_seconds=cost,attempts=history)
        if proposed is not None and proposed.get('controlled_coupling'):
            if not joint or any(ExtendedCircuit.from_dict(c['circuit'])!=ExtendedCircuit() for c in candidates):
                raise ValueError('Controlled coupling requires unchanged original recurrent dynamics')
            job.update(recurrent_fitting=False,controlled_coupling=True,new_unique_intrinsic_parameter_points=0,
                family='Matched frozen connector / input timing and strength; original Wang dynamics fixed',
                new_round_reason='Controlled coupling ablation inside the existing phase and remaining four-hour account budget; no new intrinsic parameter points')
            if proposed.get('controlled_coupling_design'):
                job.update(controlled_coupling_design=proposed['controlled_coupling_design'],
                    family='TRAIN-derived class gains / causal connector memory; full original Wang fixed',
                    new_round_reason='Verified new visual-TRAIN-only causal mappings inside the existing account budgets; original circuit and all previously incurred costs preserved')
        if offline_environment is not None:job['offline_environment']=offline_environment
        if private_bundle_inputs:
            slug_name=f'wang-source-{k}c-'+job['bundle_sha256'][:12]
            job['bundle_input']=dict(ref=account+'/'+slug_name,file_name='wang_source.bin',version=1,sha256=job['bundle_sha256'],is_private=True)
            job['expected_input_versions']={slug_name:dict(owner=account,version=1)}
        compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
        header='import json,zlib,base64\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\n'
        if private_bundle_inputs:
            header+='from pathlib import Path\nimport hashlib\n_sources=[p for p in Path("/kaggle/input").rglob(JOB["bundle_input"]["file_name"]) if hashlib.sha256(p.read_bytes()).hexdigest()==JOB["bundle_sha256"]]\nif len(_sources)!=1: raise ValueError("Expected one exact private source bundle")\nBUNDLE_BASE64=base64.b64encode(_sources[0].read_bytes()).decode()\n'
        else:header+='BUNDLE_BASE64='+repr(base64.b64encode(raw).decode())+'\n'
        description='Separate original/prior Wang parameter controls' if proposed is None else 'Six intrinsic Wang parameters vary; connector, gain, contrast and window stay fixed. The reference is original Wang dynamics with this same connector'
        if joint:description='Six actual Wang parameters and input gain/contrast/window vary jointly; TRAIN-selected connector hypotheses are frozen. Full 2,000 neurons per replica; no SNN retraining.'
        if job.get('controlled_coupling'):description='Matched TRAIN-derived connector and input duration/strength contrasts. Original recurrent parameters fixed; full2,000 neurons per replica. Existing account costs and phase cap retained.'
        if job.get('controlled_coupling_design')=='causal_train_v1':
            description='Two independently reviewed visual-TRAIN causal connectors versus the preserved reference. Global gain8, contrast1 and1000ms evidence window fixed; original recurrent parameters fixed. Full2,000 neurons per replica. Dependencies are pinned offline; actual GPU and nvcc are required.'
        notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f'# Robust spike evidence / full Wang / {k} choices\nOriginal frozen SNN. TRAIN-only learned sensory mappings. Full 20×2000 spiking circuits. {description}. Human rows remain local.'),
            nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
        for cell in notebook.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'wang_robust.ipynb';nbformat.write(notebook,path)
        if path.stat().st_size>=950000:raise ValueError('Source exceeds notebook cap; preserve preparation and use a separate private capsule input')
        job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=offline_environment is None,dataset_sources=[job['bundle_input']['ref']] if private_bundle_inputs else [],competition_sources=[],kernel_sources=[],machine_shape='NvidiaTeslaP100',
            docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_joint_wang' if joint else 'research_robust_wang',run_id=run_id,round_id=round_id,
        jobs=jobs,source_manifests=sources,human_outcomes_uploaded=False,source_round_id=source_round))
    write(work/'study_inputs.json',dict(schema='robust_wang_inputs_v1',evidence_origin_manifest=str((bank/'manifest.json').resolve()),
        human_root=str(human_root.resolve()),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        intrinsic_comparison=str(intrinsic_comparison.resolve()),intrinsic_comparison_sha256=sha(intrinsic_comparison),cpu_gate=str(cpu_gate.resolve())))
    return dict(jobs=str(manifest.resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','source-round'):p.add_argument('--'+name,required=True)
    for name in ('bank','intrinsic-comparison','human-root','cpu-gate'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--proposals',type=Path);p.add_argument('--part',default='robust-s1');p.add_argument('--private-bundle-inputs',action='store_true')
    p.add_argument('--account-3class',choices=('yasharrs','yasharrshahir','yshahir','thisisyrs'),default='yasharrs')
    p.add_argument('--account-4class',choices=('yasharrs','yasharrshahir','yshahir','thisisyrs'),default='yasharrshahir')
    a=p.parse_args();print(json.dumps(build(a.round_id,a.source_round,a.bank,a.intrinsic_comparison,a.human_root,a.cpu_gate,a.proposals,a.part,a.private_bundle_inputs,
        accounts={'3class':a.account_3class,'4class':a.account_4class})))
