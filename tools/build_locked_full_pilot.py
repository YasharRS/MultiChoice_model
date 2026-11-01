"""Prepare two private full-stimulus R1 pilots without uploads or submission.

Reuse exact private source datasets across authorized reader accounts. Only
the new stage guards, timing forecast and exact saved readout dispatch change;
all SNN evidence, Wang equations, numerical fixtures and wheels stay identical.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,inspect,json,shutil,subprocess,sys,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from behavioral.research.locked_full_pilot import make_plan,runtime_overlay,NATIVE_SEED
from behavioral.research.case_locked_readout import validate_policy
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.build_human_pilot import notebook_code
from tools.build_kernel_wang_jobs import scoped_costs,BUDGET_ROUNDS
from tools.build_kernel_wang_sampling import qualified_account
from tools.prepare_causal_coupling import offline_execute
from tools.prepare_t4_vision_retry import GPU_IMAGE
from tools.wang_source_overlay import assemble

PHASE='20261031t201300z'
STATE=ROOT.parent/'work/iterative_human_fit'/PHASE


def checked_lock(path):
    path=Path(path).resolve();lock=read(path)
    if (lock['schema']!='locked_modal_verified_case_baseline_v1'
            or lock['status']!='locked_for_prospective_input_controls'
            or lock['snn_case']!='trained' or lock['human_fit_accepted']
            or lock['nomination_uses_outer_scores']):
        raise ValueError('Previously locked trained case required; no new model selection')
    for name in ('source_review','fit_result','evidence_origin_manifest','source_job_manifest','bank'):
        if sha(lock[name])!=lock[name+'_sha256']:
            raise ValueError('Immutable model nomination changed: '+name)
    jobs=read(lock['source_job_manifest'])
    old=next(j for j in jobs['jobs'] if j['kernel_slug']==lock['source_job_ref'])
    if old['snn_case_identity']!=lock['snn_case_identity'] or sha(old['bundle_path'])!=old['bundle_sha256']:
        raise ValueError('Actual source SNN/capsule identity changed')
    origin=Path(lock['evidence_origin_manifest'])
    capsule=FrozenCaseEvidenceCapsule(origin.parent,sha(origin),lock['task'],
                                    lock['snn_case_identity']['checkpoint_sha256'])
    candidate=copy.deepcopy(lock['view_spec']['setting'])
    if candidate['mapping_sha256']!=capsule.cases[candidate['evidence_case']]['mapping_sha256']:
        raise ValueError('Locked connector changed')
    policy={key:lock['view_spec'][key] for key in ('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')}
    validate_policy(policy)
    bank=read(lock['bank'])
    while 'gated_algorithm_sha256' not in bank:
        if sha(bank['base_bank'])!=bank['base_bank_sha256']:
            raise ValueError('Saved readout derivation base changed')
        bank=read(bank['base_bank'])
    if bank['gated_algorithm_sha256']!=sha(ROOT/'behavioral/research/gated_sustained_readout.py'):
        raise ValueError('Exact saved gated/dwell algorithm changed')
    return lock,old,capsule,candidate,policy


def source_overlay(old):
    with zipfile.ZipFile(old['bundle_path']) as z:
        source=json.loads(z.read('source_manifest.json'))
        if set(z.namelist())!=set(source['files'])|{'source_manifest.json'}:
            raise ValueError('Base payload is not inventoried')
        if any(hashlib.sha256(z.read(n)).hexdigest()!=d for n,d in source['files'].items()):
            raise ValueError('Base payload changed')
        intrinsic,connector=runtime_overlay(z.read('behavioral/research/intrinsic_gpu.py').decode(),
                                          z.read('behavioral/research/connector_gpu.py').decode())
        replacement={'behavioral/research/intrinsic_gpu.py':intrinsic.encode(),
                     'behavioral/research/connector_gpu.py':connector.encode()}
        for name in ('behavioral/research/locked_readout.py',
                     'behavioral/research/gated_readout.py',
                     'behavioral/research/sustained_readout.py',
                     'behavioral/research/dominance_readout.py',
                     'behavioral/research/case_locked_readout.py',
                     'behavioral/research/gated_sustained_readout.py',
                     'behavioral/research/locked_full_pilot.py'):
            replacement[name]=(ROOT/name).read_bytes()
        for name in ('behavioral/research/locked_readout.py','behavioral/research/sustained_readout.py',
                     'behavioral/research/dominance_readout.py'):
            if name in source['files'] and source['files'][name]!=sha(ROOT/name):
                raise ValueError('Existing saved policy algorithm differs from source: '+name)
    final=copy.deepcopy(source)
    final['files'].update({n:hashlib.sha256(b).hexdigest() for n,b in replacement.items()})
    final.update(contains_human_data=False,human_outcomes_included=False,
        retained_runtime_sha256={n:d for n,d in source['files'].items() if n not in replacement},
        retained_neuronal_sha256={n:d for n,d in source['files'].items()
                                if n.startswith(('decision/','validation_evidence/'))},
        retained_evidence_sha256={n:d for n,d in source['files'].items() if n.startswith('evidence_inputs/')},
        overlay_scope='Full-presented-image R1 pilot; exact existing gated sustained policy; no equation, evidence or numerical fixture changes',
        source_overlay_changes_wang_equations=False,source_overlay_changes_evidence=False,
        overlay_base_sha256=old['bundle_sha256'])
    return dict(source_manifest=final,
                replacements_base64={n:base64.b64encode(b).decode() for n,b in replacement.items()})


def isolated_check(raw,directory):
    """Check every byte, extracting only code/evidence rather than100MB wheels."""
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=False)
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        m=json.loads(z.read('source_manifest.json'))
        for name,digest in m['files'].items():
            payload=z.read(name)
            if hashlib.sha256(payload).hexdigest()!=digest:
                raise ValueError('Assembled byte hash differs')
            if name.startswith('wheelhouse/'):continue
            path=(directory/name).resolve()
            if not path.is_relative_to(directory):raise ValueError('Escaped extraction')
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
        write(directory/'source_manifest.json',m)
    code='''import sys,pathlib,importlib
p=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(p))
for n in ('behavioral.research.intrinsic_gpu','behavioral.research.connector_gpu','behavioral.research.case_locked_readout','behavioral.research.locked_full_pilot','decision.extended_validation'):importlib.import_module(n)
for n,m in list(sys.modules.items()):
 if n.split('.')[0] in ('behavioral','bridge','decision') and getattr(m,'__file__',None):assert pathlib.Path(m.__file__).resolve().is_relative_to(p),n
print('ISOLATED_LOCKED_PILOT_PASS')
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(directory)],cwd=directory,
                          capture_output=True,text=True,timeout=60)
    (directory/'import_check.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode or 'ISOLATED_LOCKED_PILOT_PASS' not in result.stdout:
        raise RuntimeError('Portable isolated source failed: '+result.stderr)
    return m


def build(stamp):
    if len(stamp)!=16 or not all(c in '0123456789tz' for c in stamp):
        raise ValueError('Explicit UTC YYYYMMDDtHHMMSSz stamp required')
    approval_path=STATE/'account_budget_approval_v2.json';approval=read(approval_path)
    if (not approval['user_approved'] or approval['account_cap_seconds']!=18000
            or approval['related_budget_rounds']!=list(BUDGET_ROUNDS)):
        raise ValueError('Retained user budget approval changed')
    run_id=PHASE+'-pool-full-'+stamp
    target=ROOT/'dist/kaggle_parallel_vision'/run_id
    work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if target.exists() or work.exists():raise FileExistsError('Preserve every preparation')
    rows=[]
    for task,account,profile,proof_part in (
        ('3class','yasharrs','yasharrs','cases-3o-r1'),
        ('4class','yasharrshahir','personal','cases-3p-r1')):
        lock_path=STATE/f'modal_baseline_{task}_01.json'
        lock,old,capsule,candidate,policy=checked_lock(lock_path)
        qualification_path=ROOT.parent/'work/kaggle_parallel_vision'/(PHASE+'-'+proof_part)/'verified_01/comparison.json'
        qualification=qualified_account(account,PHASE,qualification_path)
        used,attempts=scoped_costs(account)
        budget=min(2700,int(approval['account_cap_seconds']-used))
        plan=make_plan(capsule,task,candidate)
        forecast=450+40*len(plan['batches'])+300
        if forecast>budget:raise ValueError('Retained budget cannot cover full R1 pilot')
        rows.append((task,account,profile,lock_path,lock,old,capsule,policy,qualification,used,attempts,budget,plan,forecast))
    disk=shutil.disk_usage(ROOT.anchor).free
    required=sum(Path(r[5]['bundle_path']).stat().st_size*2 for r in rows)+200*1024**2
    if disk<required:raise OSError('Need space for staged source, all published bytes and reserve before submission')
    target.mkdir(parents=True);work.mkdir(parents=True);jobs=[];manifests={};checks=[]
    for task,account,profile,lock_path,lock,old,capsule,policy,qualification,used,attempts,budget,plan,forecast in rows:
        k=int(task[0]);overlay=source_overlay(old)
        raw=assemble(Path(old['bundle_path']).read_bytes(),old['bundle_sha256'],overlay)
        bundle=target/f'source_K{k}.zip';bundle.write_bytes(raw)
        isolation=ROOT.parent/'work'/('lp'+str(k)+'_'+stamp)
        source=isolated_check(raw,isolation);manifests[str(k)]=source
        portable=FrozenCaseEvidenceCapsule(isolation/'evidence_inputs',old['evidence_capsule']['manifest_sha256'],task,
                                         old['expected_checkpoint_sha256'][task])
        if make_plan(portable,task,plan['candidates'][0])!=plan:
            raise ValueError('Transported full stimulus/slot plan differs')
        job=copy.deepcopy(old);job.pop('notebook_sha256',None)
        name=f'wang-pool-{k}c';folder=target/name;folder.mkdir()
        dataset=old['bundle_input'];owner,slug=dataset['ref'].split('/')
        job.update(job=name,account=account,profile=profile,kernel_slug=f'{account}/wang-pool-{k}c-r1-{stamp}',
            directory=str(folder),run_id=run_id,round_id=PHASE,stage='research_locked_full_pilot',
            pilot_stage=plan['stage'],comparison_stage=plan['stage'],operation='locked_full_presented_stimulus_R1',
            family='Locked trained Conv3–Wang full noisy-stimulus R1 pilot',full_pilot=True,
            native_plan=plan,native_seed=NATIVE_SEED,decision_readout=policy,
            locked_confidence_kind=lock['confidence'],evaluation_lock_sha256=sha(lock_path),
            deployment_lock=str(lock_path),deployment_lock_sha256=sha(lock_path),
            recurrent_fitting=False,input_search=False,joint_search=False,kernel_comparison=False,
            frozen_case_comparison=False,snn_training=False,human_fitting=False,human_data_uploaded=False,
            varied_intrinsic_dimensions=[],varied_sensory_dimensions=[],native_execution=None,
            stimulus_envelope_ms=50+plan['candidates'][0]['window_ms'],
            bundle_path=str(bundle),bundle_sha256=sha(bundle),bundle_input=dataset,
            pilot_base_bundle_path=old['bundle_path'],pilot_base_bundle_sha256=old['bundle_sha256'],
            bundle_assembly=dict(kind='deterministic_stored_zip_overlay_v1',base_sha256=old['bundle_sha256'],
                final_sha256=sha(bundle),overlay_sha256=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest(),
                assembler_sha256=sha(ROOT/'tools/wang_source_overlay.py')),
            expected_input_versions={slug:dict(owner=owner,version=1)},
            wall_seconds=budget,round_account_budget_seconds=18000,
            prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,budget_related_rounds=list(BUDGET_ROUNDS),
            budget_approval_sha256=sha(approval_path),full_pilot_forecast_seconds=forecast,
            requested_machine_shape='NvidiaTeslaT4',qualification=qualification,
            no_automatic_retry=True,no_automatic_next_stage=True,
            new_round_reason='Close current locked trained-model full-stimulus gap; retain all existing phase costs')
        header='import base64,hashlib,io,json,zipfile\nfrom pathlib import Path\nJOB='+repr(job)+'\nOVERLAY='+repr(overlay)+'\n'
        header+=inspect.getsource(assemble)+'\n'
        header+="_inputs=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\n"
        header+="if len(_inputs)!=1:raise ValueError('Expected one exact authorized private source v1')\n_assembled=assemble(_inputs[0].read_bytes(),JOB['bundle_assembly']['base_sha256'],OVERLAY)\nif hashlib.sha256(_assembled).hexdigest()!=JOB['bundle_sha256']:raise ValueError('Assembled source differs')\nBUNDLE_BASE64=base64.b64encode(_assembled).decode()\n"
        boot,execute=notebook_code()
        execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
        execute=offline_execute(execute)
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
            '# Fixed trained Vision–Wang: full human-stimulus R1 pilot\nAll540/720 presented noisy images, exact saved gated+dwell policy. Twenty independent2000-neuron circuits,0.1ms Euler float64. No SNN training, parameter search or human rows. R1 is not final R10 confirmation.'),
            nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'locked_full_pilot.ipynb';nbformat.write(nb,path);job['notebook_sha256']=sha(path)
        write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
            language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[dataset['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',
            docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job);checks.append(dict(task=task,account=account,forecast_seconds=forecast,wall_cap_seconds=budget,
            prior_charged_seconds=used,isolated_imports=True,evidence_unchanged=True,
            original_neuronal_files=len(source['retained_neuronal_sha256']),neural_image_paths=plan['coverage']['native_data_paths']))
    path=target/'jobs_manifest.json'
    write(path,dict(schema='parallel_vision_jobs_v1',run_id=run_id,round_id=PHASE,
                   stage='research_locked_full_pilot',jobs=jobs,source_manifests=manifests))
    report=dict(status='prepared_not_submitted',jobs=str(path),state=str(work/'deployment.json'),checks=checks,
                disk_free_before_bytes=disk,disk_reserve_required_bytes=required,new_source_uploads=0,
                new_human_fits=0,no_automatic_retry=True,goal_complete=False)
    write(work/'preparation.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    print(json.dumps(build(p.parse_args().stamp)))
