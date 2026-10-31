"""Prepare one fresh-stream shard of a locked, full-size Wang confirmation.

Preparation does not upload or submit. The actual selected native bank and all
ten converged human validation folds must exist before a model can be locked.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,io,json,sys,zipfile,zlib
from pathlib import Path
import nbformat
import math
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.repeated_plan import make_repeated_plan
from behavioral.research.repeated_subset_plan import make_subset_plan
from behavioral.research.gated_readout import GATE_FRACTIONS
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended_validation import source_hashes
from tools.build_human_pilot import notebook_code,isolated_import_check
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_t4_vision_retry import GPU_IMAGE


def locked_fit(path,task,base,component='selected'):
    path=Path(path);value=read(path)
    if value['status']!='complete' or value['task']!=task:raise ValueError('A completed actual native fit is required')
    # The caller supplies the native proof explicitly below; never infer it
    # from candidate names or use a surrogate prediction as an observation.
    if component not in ('selected','original') or not value.get(component):
        raise ValueError('The requested actual selected/original model is unavailable')
    chosen=value[component]
    if component=='original':
        from decision.extended import ExtendedCircuit
        if ExtendedCircuit.from_dict(chosen['setting']['circuit'])!=ExtendedCircuit():
            raise ValueError('The repeated reference changed original Wang dynamics')
        if 'joint_reference' in base and any(chosen['setting'][key]!=base['joint_reference'][key]
                for key in ('gain','contrast','window_ms','evidence_case','mapping_sha256')):
            raise ValueError('The repeated reference changed its registered sensory input')
    report=read(path.parent/'refined/comparison.json')
    if report['binding']['bank_sha256']!=value['bank_sha256']:raise ValueError('CV and selected native bank differ')
    for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256'):
        if report['binding'][key]!=value['coverage']['binding'][key]:raise ValueError('Selected human calibration provenance differs')
    found=[c for c in report['cases'] if c['setting']==chosen['setting'] and c['threshold_hz']==chosen['threshold_hz'] and c['confidence']==chosen['confidence']]
    if len(found)!=1 or found[0]['status']!='converged':raise ValueError('Selected model lacks converged observation fits')
    case=found[0];folds=case['folds']
    if len(folds)!=10 or {(f['grouping'],f['fold']) for f in folds}!={(kind,i) for kind in ('source','subject') for i in range(5)} or any(f['status']!='converged' for f in folds):raise ValueError('Ten converged validation folds required')
    for key,v in chosen['aggregate'].items():
        if not np.isclose(v,np.mean([f['validation'][key] for f in folds]),atol=1e-12,rtol=1e-12):raise ValueError('Stored selected score differs from actual folds')
    setting=chosen['setting'];gate=setting.get('readout_gate_fraction',0.)
    if setting.get('readout_rule','threshold_gate')!='threshold_gate':
        raise ValueError('This readout family requires explicit repeated runtime/collector support; never substitute a threshold gate')
    if gate not in GATE_FRACTIONS or setting['evidence_case'] not in {c['evidence_case'] for c in base['native_plan']['candidates']}:
        raise ValueError('Selected source/readout differs from the native sensory template')
    return chosen,value


def carried_round_costs(round_id,base_round,account,rounds,already_counted=()):
    """Retain terminal prior-phase costs without turning them into a new cap.

    Active/unpreserved previous jobs still fail through previous_costs. A new
    explicit confirmation phase does not erase failed or successful old work.
    """
    rounds=list(rounds)
    if len(rounds)!=len(set(rounds)) or any(not r or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789' for c in r)
            or r in (round_id,base_round) for r in rounds):
        raise ValueError('Distinct additional prior rounds, excluding current/base, required')
    seen={(a['ref'],a['version']) for a in already_counted};result={}
    for previous in sorted(rounds):
        used,attempts=previous_costs(previous,account)
        if not math.isfinite(used) or used<0:raise ValueError('Invalid preserved previous cost')
        for attempt in attempts:
            identity=attempt['ref'],attempt['version']
            if identity in seen:raise ValueError('A submitted version was counted in two budget phases')
            seen.add(identity)
        result[previous]=dict(gpu_wall_seconds=used,attempts=attempts,
            historical_round_within_four_hour_cap=used<=14400)
    return result


def build(round_id,base_jobs,fit_result,bank_proof,task,account,profile,shard_index,shard_count,*,repeats=10,neural_seed=20261031,scope='full',component='selected',attempt_tag=None,carry_rounds=(),dual_gpu_proof=None,subset_pairing='packed_subset_v1'):
    if scope not in ('full','search_subset'):raise ValueError('Explicit full or search_subset scope required')
    subset=scope=='search_subset'
    if account not in ('yasharrs','yasharrshahir','yshahir','thisisyrs'):raise ValueError('Unknown isolated account')
    if profile!=dict(yasharrs='yasharrs',yasharrshahir='personal',yshahir='yshahir',thisisyrs='thisisyrs')[account]:
        raise ValueError('Account and isolated credential profile differ')
    if not subset and subset_pairing!='packed_subset_v1':raise ValueError('Subset pairing cannot change a full plan')
    if not round_id or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789' for c in round_id):raise ValueError('Invalid confirmation round')
    if attempt_tag is not None and (not 1<=len(attempt_tag)<=8 or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789' for c in attempt_tag)):
        raise ValueError('Explicit short alphanumeric attempt tag required; existing versions remain immutable')
    base_jobs,fit_result,bank_proof=map(Path,(base_jobs,fit_result,bank_proof));parent=read(base_jobs)
    base=next(j for j in parent['jobs'] if j['tasks']==[task]);k=int(task[0])
    if round_id==base['round_id']:raise ValueError('Confirmation needs its own recorded phase, retaining previous costs')
    chosen,fitted=locked_fit(fit_result,task,base,component);proof=read(bank_proof)
    if proof['status']!='verified' or sha(bank_proof)!=fitted['bank_sha256'] or proof['cohort_sha256']!=base['cohort_sha256']:raise ValueError('Selected fit/native/cohort lineage differs')
    entry=next(j for j in proof['jobs'] if j['task']==task)
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Selected actual neural outputs changed')
    if not entry['threshold_eligibility'].get(chosen['setting']['id'],{}).get(str(chosen['threshold_hz']),False):raise ValueError('Selected readout failed the no-sensory control')
    with Path(entry['endpoint_path']).open() as stream:
        native=next((r for line in stream if (r:=json.loads(line))['candidate']==chosen['setting']['id'] and r['threshold_hz']==chosen['threshold_hz']),None)
    if native is None or native['setting']!=chosen['setting']:raise ValueError('Selected parameters are not bound to actual native paths')
    used,attempts=previous_costs(round_id,account);previous,history=previous_costs(base['round_id'],account)
    carried=carried_round_costs(round_id,base['round_id'],account,carry_rounds,[*attempts,*history])
    origin=Path(base['evidence_origin_manifest'])
    if sha(origin)!=base['evidence_origin_manifest_sha256']:raise ValueError('Original sensory capsule changed')
    local=EvidenceCapsule(origin.parent,sha(origin),task,base['expected_checkpoint_sha256'][task])
    setting=chosen['setting'];source_ids=None
    if subset:
        # This is exactly the previously evaluated source bank, selected before
        # its outcomes existed. Do not pick easy images or omit noisy variants.
        with Path(entry['endpoint_path']).open() as stream:
            source_ids=sorted({r['source_id'] for line in stream if
                (r:=json.loads(line))['candidate']==setting['id'] and
                r['threshold_hz']==chosen['threshold_hz'] and r['noise_level']>0})
        from collections import Counter
        source_labels={r['source_id']:r['label'] for r in local.samples['test_noisy'] if r['source_id'] in source_ids}
        if Counter(source_labels.values())!={c:10 for c in range(k)}:
            raise ValueError('The registered search subset needs all ten sources per class')
    def planned(capsule):
        options=dict(repeats=repeats,shard_index=shard_index,shard_count=shard_count,neural_seed=neural_seed)
        return make_subset_plan(capsule,task,setting,source_ids,pairing=subset_pairing,**options) if subset else make_repeated_plan(capsule,task,setting,**options)
    plan=planned(local);adoption=None
    if dual_gpu_proof is not None:
        from behavioral.research.parallel_validation import adoption_receipt
        adoption=adoption_receipt(dual_gpu_proof,ROOT)
    budget=min(3600,int(14400-used))
    # The dual-device path reserves a full 20 minutes for two compilations,
    # both CUDA gates and an actual-image serial/concurrent replay.
    forecast=(math.ceil(len(plan['batches'])/2)*34.+1200.+300.) if adoption else len(plan['batches'])*32.+450.+300.
    if forecast>budget:raise ValueError('Measured conservative batch/setup/save estimate exceeds remaining account/notebook budget')
    if sha(base['bundle_path'])!=base['bundle_sha256']:raise ValueError('Native source template changed')
    with zipfile.ZipFile(base['bundle_path']) as archive:
        source=json.loads(archive.read('source_manifest.json'))
        files={n:archive.read(n) for n in archive.namelist() if n!='source_manifest.json'}
    if any(hashlib.sha256(files[n]).hexdigest()!=digest for n,digest in source['files'].items()):raise ValueError('Source template payload changed')
    gate=json.loads(files['validation_evidence/tunable/report.json'])
    if not gate['passed'] or gate['source_hashes']!=source_hashes():raise ValueError('Full-size CPU validation no longer matches circuit source')
    for name in ('behavioral/research/intrinsic_gpu.py','behavioral/research/connector_gpu.py','behavioral/research/gated_readout.py','behavioral/research/repeated_plan.py','behavioral/research/repeated_subset_plan.py','behavioral/research/repeated_subset_validation.py'):
        files[name]=(ROOT/name).read_bytes()
    if adoption:
        for name in ('behavioral/research/parallel_gpu.py','behavioral/research/dual_gpu.py'):
            files[name]=(ROOT/name).read_bytes()
        files['validation_evidence/dual_gpu_adoption.json']=json.dumps(adoption,sort_keys=True).encode()
    tag='subset' if subset else 'full'
    model_tag='' if component=='selected' else '-reference'
    suffix='-'+attempt_tag if attempt_tag is not None else ''
    part=f'{tag}{model_tag}-{k}c-s{shard_index}'+suffix;run_id=round_id+'-'+part;prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError('Never replace a prepared confirmation shard')
    prepared.mkdir(parents=True);work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    source=copy.deepcopy(source);source.update(files={n:hashlib.sha256(v).hexdigest() for n,v in sorted(files.items())},contains_human_data=False,human_outcomes_included=False)
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,value in sorted(dict(files,**{'source_manifest.json':json.dumps(source,sort_keys=True).encode()}).items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,value)
    raw=memory.getvalue();bundle=prepared/f'source_K{k}.zip';bundle.write_bytes(raw)
    isolated=prepared/f'isolated_import_K{k}';isolated_import_check(raw,isolated,extra_modules=('bridge.evidence_capsule','behavioral.research.gated_readout','behavioral.research.repeated_plan')+(('behavioral.research.parallel_gpu',) if adoption else ()))
    capsule=EvidenceCapsule(isolated/'evidence_inputs',base['evidence_capsule']['manifest_sha256'],task,base['expected_checkpoint_sha256'][task])
    case=capsule.cases[setting['evidence_case']]
    if setting['mapping_sha256']!=case['mapping_sha256']:raise ValueError('Selected mapping differs from immutable sensory capsule')
    if planned(capsule)!=plan:raise ValueError('Portable/local confirmation plans differ')
    lock=dict(schema='fixed_full_wang_evaluation_lock_v1',task=task,setting=setting,readout=dict(threshold_hz=chosen['threshold_hz'],gate_fraction=setting.get('readout_gate_fraction',0.)),
        confidence_kind=chosen['confidence'],selection_result_sha256=sha(fit_result),selection_cv_sha256=sha(fit_result.parent/'refined/comparison.json'),
        selection_native_proof_sha256=sha(bank_proof),base_jobs_manifest_sha256=sha(base_jobs),evidence_origin_manifest_sha256=base['evidence_origin_manifest_sha256'],
        native_repetitions=repeats,neural_seed=neural_seed,internal_selection=True,independent_final_test=False,all_human_fit_criteria_met=fitted['initial_criteria_met'],
        confirmation_is_new_parameter_search=False,repeated_scope=scope,source_component=component,
        full_stimulus_evaluation=not subset,subset_source_ids=source_ids,goal_complete=False)
    if subset and subset_pairing!='packed_subset_v1':lock['native_pairing']=subset_pairing
    write(work/'evaluation_lock.json',lock);lock_sha=sha(work/'evaluation_lock.json')
    name=f'wang-{tag}{model_tag}-{k}c-s{shard_index}'+suffix;folder=prepared/name;folder.mkdir();slug=account+'/'+name+'-'+round_id
    job=copy.deepcopy(base)
    for key in ('proposal_sha256','parameter_order','search_bounds','notebook_sha256','preflight','model_source'):job.pop(key,None)
    job.update(job=name,account=account,profile=profile,run_id=run_id,round_id=round_id,directory=str(folder.resolve()),kernel_slug=slug,
        stage=f'research_wang_{tag}_repeated',operation=f'frozen_{tag}_repeated_confirmation',family='Fixed full Wang; ten fresh native paths per image'+(' / internal noisy subset' if subset else ''),
        pilot_stage=plan['stage'],comparison_stage=plan['stage'],native_plan=plan,native_seed=neural_seed,
        bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),wall_seconds=budget,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        previous_scientific_round_gpu_wall_seconds=previous,previous_scientific_round_attempts=history,
        new_round_reason='Fresh native-stream '+('internal-subset sampling diagnostic' if subset else 'full-coverage confirmation')+'; circuit, connector and readout already locked. Previous fitting/search costs retained.',
        recurrent_fitting=False,decision_readout=lock['readout'],locked_confidence_kind=chosen['confidence'],evaluation_lock_sha256=lock_sha,
        confirmation_forecast_seconds=forecast,stimulus_envelope_ms=50+setting['window_ms'])
    if attempt_tag is not None:job['confirmation_attempt_tag']=attempt_tag
    if adoption:
        from behavioral.research.parallel_gpu import BACKEND
        job.update(native_execution=BACKEND,dual_gpu_adoption_receipt=adoption,requested_machine_shape='NvidiaTeslaT4')
    if carried:
        job['additional_previous_scientific_rounds']=carried
        job['recorded_prior_scientific_round_gpu_wall_seconds']=previous+sum(c['gpu_wall_seconds'] for c in carried.values())
        job['new_round_reason']+=' Additional prior phases and their failed/successful exact versions are retained explicitly; only this registered phase receives a new account cap.'
    # Per-shard identity and allocation must not change the shared model lock.
    if 'mapping_sha256' in setting and setting['mapping_sha256']!=case['mapping_sha256']:raise ValueError('Mapping changed')
    ref=account+f'/wang-source-{k}c-'+job['bundle_sha256'][:12]
    job['bundle_input']=dict(ref=ref,file_name='wang_source.bin',version=1,sha256=job['bundle_sha256'],is_private=True)
    job['expected_input_versions']={ref.split('/')[1]:dict(owner=account,version=1)}
    compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
    header='import json,zlib,base64\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\n'
    header+='from pathlib import Path\nimport hashlib\n_sources=[p for p in Path("/kaggle/input").rglob(JOB["bundle_input"]["file_name"]) if hashlib.sha256(p.read_bytes()).hexdigest()==JOB["bundle_sha256"]]\nif len(_sources)!=1: raise ValueError("Expected one exact private source bundle")\nBUNDLE_BASE64=base64.b64encode(_sources[0].read_bytes()).decode()\n'
    boot,execute=notebook_code();execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
    if adoption:execute=execute.replace('from behavioral.research.intrinsic_gpu import run_stage','from behavioral.research.parallel_gpu import run_stage')
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f'# {tag.title()} {k}-choice Wang confirmation\nFrozen SNN, connector, recurrent parameters and decision readout. Full 20×2000 circuits. No human rows or parameter optimization in this worker. '+('Internal noisy search subset; this is not full image coverage.' if subset else 'Full clean/noisy image coverage.')),nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    for cell in notebook.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    path=folder/'wang_full_repeated.ipynb';nbformat.write(notebook,path)
    if path.stat().st_size>=950000:raise ValueError('Prepared notebook exceeds source limit')
    job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[ref],competition_sources=[],kernel_sources=[],machine_shape='NvidiaTeslaT4' if adoption else 'NvidiaTeslaP100',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    destination=prepared/'jobs_manifest.json';write(destination,dict(schema='parallel_vision_jobs_v1',stage=f'research_wang_{tag}_repeated',run_id=run_id,round_id=round_id,jobs=[job],source_manifests={str(k):source},human_outcomes_uploaded=False))
    return dict(jobs=str(destination.resolve()),state=str((work/'deployment.json').resolve()),evaluation_lock_sha256=lock_sha)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True)
    for name in ('base-jobs','fit-result','bank-proof'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('task','account','profile'):p.add_argument('--'+name,required=True)
    for name in ('shard-index','shard-count'):p.add_argument('--'+name,type=int,required=True)
    p.add_argument('--repeats',type=int,default=10);p.add_argument('--neural-seed',type=int,default=20261031)
    p.add_argument('--scope',choices=('full','search_subset'),default='full')
    p.add_argument('--component',choices=('selected','original'),default='selected')
    p.add_argument('--attempt-tag',help='Distinct immutable preparation; needs a new manual scientific review and includes all prior same-round account costs')
    p.add_argument('--carry-round',dest='carry_rounds',action='append',default=[],help='Additional completed/preserved related phase whose costs remain recorded; repeat for each earlier phase')
    p.add_argument('--dual-gpu-proof',type=Path,help='Preserved independent full-neuron two-device proof; actual-image replay is still mandatory before executing batches')
    p.add_argument('--subset-pairing',choices=('packed_subset_v1','full_reference_slots_v1'),default='packed_subset_v1')
    a=p.parse_args();print(json.dumps(build(a.round_id,a.base_jobs,a.fit_result,a.bank_proof,a.task,a.account,a.profile,a.shard_index,a.shard_count,repeats=a.repeats,neural_seed=a.neural_seed,scope=a.scope,component=a.component,attempt_tag=a.attempt_tag,carry_rounds=a.carry_rounds,dual_gpu_proof=a.dual_gpu_proof,subset_pairing=a.subset_pairing)))
