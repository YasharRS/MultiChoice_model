"""Matched input timing/gain controls on the frozen TRAIN-selected K4 connector.

Prepare only. Reuse validated CUDA runtime bytes and the account-owned private
capsule; retain the phase budget. No SNN or intrinsic parameter changes.
"""
from pathlib import Path
import argparse,ast,base64,copy,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from bridge.evidence_capsule import EvidenceCapsule
from behavioral.research.connector_plan import make_plan
from behavioral.research.joint_search import rate_constraint
from decision.extended import ExtendedCircuit
from tools.build_locked_wang_sampling import qualified_account
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_targeted_wang_stage import replace_job
from tools.wang_account_qualification import private_base


def candidates(case):
    pairs=[(1000.,8.),(250.,8.),(500.,8.),(1000.,2.),(1000.,16.)]
    return [dict(id='coupling-'+str(i),evidence_case=case,window_ms=window,gain=gain,contrast=1.,
                 circuit=ExtendedCircuit().to_dict(),proposal='prespecified_memory_timing_gain_controls')
            for i,(window,gain) in enumerate(pairs)]


def without_job(code):
    tree=ast.parse(code)
    tree.body=[n for n in tree.body if not (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets))]
    return ast.dump(tree,include_attributes=False)


def replay_source_header(code,bundle,input_root):
    input_root=Path(input_root).resolve();input_root.mkdir(parents=True,exist_ok=False)
    os.link(bundle,input_root/'wang_source.bin');nodes=[]
    for node in ast.parse(code).body:
        nodes.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BUNDLE_BASE64' for t in node.targets):break
    else:raise ValueError('No explicit source bootstrap boundary')
    class LocalInput(ast.NodeTransformer):
        def visit_Constant(self,node):
            return ast.copy_location(ast.Constant(str(input_root)),node) if node.value=='/kaggle/input' else node
    header=ast.fix_missing_locations(LocalInput().visit(ast.Module(body=nodes,type_ignores=[])))
    env={};exec(compile(header,'prepared_source_header','exec'),env)
    if hashlib.sha256(base64.b64decode(env['BUNDLE_BASE64'])).hexdigest()!=sha(bundle):raise ValueError('Actual prepared source header differs')
    return dict(status='passed',exact_prepared_header_executed=True,source_sha256=sha(bundle))


def prepare(parent_lock,review_path,account,part):
    parent_lock,review_path=map(lambda p:Path(p).resolve(),(parent_lock,review_path))
    lock=read(parent_lock);review=read(review_path);fit_path=review_path.parent.parent/'fit_4class/result.json'
    if (lock['task']!='4class' or review['status']!='verified' or all(review['within_human_bounds'].values())
            or review['proof']['fit_result_sha256']!=sha(fit_path)):
        raise ValueError('Reviewed unsuccessful K4 human comparison required')
    original=read(lock['source_jobs']);old=next(j for j in original['jobs'] if j['tasks']==['4class']);phase=old['round_id']
    if sha(lock['source_jobs'])!=lock['source_jobs_sha256'] or sha(old['bundle_path'])!=old['bundle_sha256']:
        raise ValueError('Original source/evidence changed')
    qualification=qualified_account(account,phase);used,attempts=previous_costs(phase,account)
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Safe immutable stage name required')
    case=lock['calibrations']['reference']['view']['setting']['evidence_case'];origin=Path(old['evidence_origin_manifest'])
    if sha(origin)!=old['evidence_origin_manifest_sha256']:raise ValueError('TRAIN-selected evidence changed')
    capsule=EvidenceCapsule(origin.parent,sha(origin),'4class',old['expected_checkpoint_sha256']['4class'])
    selection=read(origin.parent/'visual_train_selection.json')
    if case not in selection['selection']['4class'] or selection['test_used_for_selection'] or selection['human_outcomes_used']:
        raise ValueError('Original visual-TRAIN connector required')
    chosen=candidates(case)
    if not all(rate_constraint(capsule,c)['valid'] for c in chosen):raise ValueError('Sensory rate domain exceeded; never clip')
    plan=make_plan(capsule,'4class',chosen);forecast=450+45*len(plan['batches'])+300;budget=min(3600,int(14400-used))
    if forecast>budget:raise ValueError('Retained phase/notebook cap cannot cover all batches and saving')
    run_id=phase+'-'+part;target=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if target.exists() or work.exists():raise FileExistsError('Never replace an existing preparation')
    base=dict(private_base(old,account,phase,ROOT),file_name='wang_source.bin');name='wang-4c-timing-m1';folder=target/name;folder.mkdir(parents=True)
    job=copy.deepcopy(old)
    for key in ('controlled_intrinsic','varied_intrinsic_dimensions','fixed_intrinsic_dimensions','joint_search',
                'immutable_runtime_reuse','notebook_sha256','proposal_sha256','parameter_order','search_bounds'):
        job.pop(key,None)
    job.update(job=name,account=account,profile=account,run_id=run_id,round_id=phase,directory=str(folder.resolve()),
        kernel_slug=account+'/'+name+'-'+phase,native_plan=plan,wall_seconds=budget,prior_gpu_wall_seconds=used,
        prior_gpu_attempts=attempts,round_account_budget_seconds=14400,confirmation_forecast_seconds=forecast,
        requested_machine_shape='NvidiaTeslaT4',bundle_input=base,
        expected_input_versions={base['ref'].split('/')[1]:dict(owner=account,version=1)},
        recurrent_fitting=False,controlled_coupling=True,new_unique_intrinsic_parameter_points=0,
        snn_training=False,human_data_uploaded=False,sensory_parameters_fitted=True,qualification=qualification,
        family='Matched input timing/gain; same TRAIN-selected memory connector; original full Wang',
        input_search=dict(gain=[2.,8.,16.],contrast=[1.],window_ms=[250.,500.,1000.],evidence_case=[case],
                          design='Five prespecified controls; no TEST-selected winner'),
        joint_reference=dict(chosen[0],mapping_sha256=capsule.cases[case]['mapping_sha256']),
        reference_scope='Original circuit with this same fixed memory connector; baseline replay is not an extra independent neural repetition',
        new_round_reason='Test delayed-input kinetics after independently reviewed readout repair failed; same phase/account caps retained',
        no_automatic_retry=True,no_automatic_next_stage=True,stimulus_envelope_ms=1050.)
    notebook=nbformat.read(Path(old['directory'])/'wang_robust.ipynb',as_version=4);codes=[c for c in notebook.cells if c.cell_type=='code']
    if len(codes)!=2:raise ValueError('Reviewed bootstrap/execution pair required')
    original_boot=codes[0].source;codes[0].source=replace_job(original_boot,job)
    if without_job(codes[0].source)!=without_job(original_boot):raise ValueError('Executed bootstrap changed beyond explicit JOB parameters')
    header_replay=replay_source_header(codes[0].source,old['bundle_path'],work/'bootstrap_input')
    for c in codes:c.outputs=[];c.execution_count=None;ast.parse(c.source)
    notebook.cells[0].source='# Full Wang / frozen memory connector / input timing and gain\nOriginal2000 neurons,dt0.1ms Euler float64; five matched settings;20 independent circuits/batch. No SNN training or intrinsic tuning. No raw human data. Input ranges are prespecified; model selection requires grouped internal human validation. One-hour notebook cap; existing four-hour account phase cap retained.'
    path=folder/'wang_robust.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    metadata=read(Path(old['directory'])/'kernel-metadata.json');metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],dataset_sources=[base['ref']])
    if not metadata['is_private'] or not metadata['enable_gpu']:raise ValueError('Private GPU execution required')
    write(folder/'kernel-metadata.json',metadata);write(folder/'job-spec.json',job)
    manifest=dict(original,run_id=run_id,jobs=[job]);write(target/'jobs_manifest.json',manifest)
    report=dict(status='prepared_not_submitted',jobs=str(target/'jobs_manifest.json'),state=str(work/'deployment.json'),
        previous_review=str(review_path),previous_review_sha256=sha(review_path),
        forecast_seconds=forecast,phase_seconds_used=used,wall_cap_seconds=budget,planned_batches=len(plan['batches']),
        candidates=chosen,unchanged_runtime_source_sha256=old['bundle_sha256'],only_bootstrap_JOB_assignment_changed=True,
        source_header_replay=header_replay,
        new_dataset_upload=False,new_intrinsic_parameter_points=0,new_snn_training=False,
        full_stimulus_evaluation=False,baseline_replay_not_an_independent_neural_repeat=True,goal_complete=False,code_sha256=sha(__file__))
    write(work/'preparation.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','review'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('account','part'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=prepare(a.lock,a.review,a.account,a.part)
    print(json.dumps({k:r[k] for k in ('status','jobs','state','forecast_seconds','phase_seconds_used','planned_batches')}))
