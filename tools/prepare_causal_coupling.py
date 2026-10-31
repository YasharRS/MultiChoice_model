"""Registered native comparison of TRAIN-locked causal connector hypotheses."""
from pathlib import Path
import argparse,ast,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended import ExtendedCircuit
from behavioral.research.connector_plan import make_plan
from behavioral.research.joint_search import BOUNDS,PARAMETER_ORDER,rate_constraint
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.build_wang_jobs import PACKAGES


DESIGN='causal_train_v1'


def candidates(capsule,task):
    lock=capsule.locked_selection
    if lock.get('schema')!='locked_causal_train_selection_v1' or lock['test_used_for_selection'] or lock['human_outcomes_used']:
        raise ValueError('Independently locked causal visual-TRAIN hypotheses required')
    names=list(lock['selection'][task]);reference='reference-global-temporal'
    if reference not in names or set(names)!=set(capsule.cases) or len(names)!=3:raise ValueError('Original reference and two locked causal nominees required')
    names=[reference,*[n for n in names if n!=reference]]
    return [dict(id='coupling-'+str(i),evidence_case=name,gain=8.,contrast=1.,window_ms=1000.,
        circuit=ExtendedCircuit().to_dict(),proposal='TRAIN-only causal class-gain/memory hypothesis') for i,name in enumerate(names)]


def wheel_files(proposed):
    path=Path(proposed['offline_wheelhouse']['manifest_path']);manifest=read(path)
    if sha(path)!=proposed['offline_wheelhouse']['manifest_sha256'] or manifest['status']!='prepared' or manifest['packages']!=PACKAGES:
        raise ValueError('Pinned offline environment changed')
    files={'wheelhouse/manifest.json':path.read_bytes()}
    for name,info in manifest['files'].items():
        p=(path.parent/'wheels'/name).resolve()
        if p.parent!=(path.parent/'wheels').resolve() or sha(p)!=info['sha256']:raise ValueError('Offline wheel changed or escaped')
        files['wheelhouse/'+name]=p.read_bytes()
    return files,dict(manifest_sha256=sha(path),python_versions=[t['python'] for t in manifest['targets']],packages=PACKAGES,
        installation='offline_no_index',bytes=sum(f['bytes'] for f in manifest['files'].values()))


def offline_execute(execute):
    anchor='try:\n    print("WANG_STAGE installing_dependencies", flush=True)'
    if execute.count(anchor)!=1:raise ValueError('Unexpected notebook bootstrap template')
    guard='''try:
    import shutil
    _runtime=str(sys.version_info.major)+"."+str(sys.version_info.minor)
    if _runtime not in JOB["offline_environment"]["python_versions"]:
        raise RuntimeError("Pinned Brian2 environment does not support worker Python "+_runtime)
    print("WANG_STAGE "+json.dumps(dict(phase="hardware_preflight",measured_at=datetime.now(timezone.utc).isoformat())),flush=True)
    _driver=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=10)
    if not _driver.stdout.strip():raise RuntimeError("No actual NVIDIA GPU; no CPU fallback")
    _nvcc=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    _compiler=subprocess.run([_nvcc,"--version"],capture_output=True,text=True,check=True,timeout=10)
    job_manifest["hardware_preflight"]=dict(gpu_query=_driver.stdout,nvcc_version=_compiler.stdout,python=_runtime,measured_at=datetime.now(timezone.utc).isoformat(),source="actual_nvidia_smi_and_nvcc",torch_required=False)
    save_manifest()
    print("WANG_STAGE "+json.dumps(dict(phase="installing_dependencies",measured_at=datetime.now(timezone.utc).isoformat(),source="pinned_offline_wheels")),flush=True)
    print("WANG_STAGE installing_dependencies", flush=True)'''
    execute=execute.replace(anchor,guard)
    options='"--retries", "2", "--timeout", "30", *JOB["packages"]]'
    if execute.count(options)!=1:raise ValueError('Unexpected package installer template')
    execute=execute.replace(options,'"--no-index", "--find-links", str(CODE / "wheelhouse"), *JOB["packages"]]')
    ast.parse(execute);return execute


def prepare(round_id,part,bank,wheelhouse,output,accounts=None):
    bank,wheelhouse,output=(Path(p).resolve() for p in (bank,wheelhouse,output))
    if output.exists():raise FileExistsError('Keep registered native preparations immutable')
    accounts=accounts or {'3class':'yshahir','4class':'thisisyrs'}
    from tools.build_robust_wang_jobs import account_assignments
    account_assignments(accounts)
    if not (ROOT.parent/'work/iterative_human_fit'/round_id/'continuation.json').is_file():raise ValueError('Existing budgeted scientific phase required')
    manifest=read(bank/'manifest.json');proposal=dict(schema='joint_wang_candidates_v1',round_id=round_id,part=part,
        circuit_variant='extended_runtime_v2',evidence_manifest_sha256=sha(bank/'manifest.json'),parameter_order=PARAMETER_ORDER,search_bounds=BOUNDS.tolist(),
        input_search=dict(gain_range=[8.,8.],contrast=[1.],window_ms=[1000.],design='Fixed original circuit/input envelope; compare TRAIN-derived connector calibration only'),
        candidates_by_task={},reference_by_task={},controlled_coupling=True,controlled_coupling_design=DESIGN,
        new_unique_intrinsic_parameter_points=0,snn_training=False,human_data_uploaded=False,candidate_selection_uses_TEST_accuracy=False,
        candidate_selection_uses_human_responses=False,accounts=accounts,budgets={},
        offline_wheelhouse=dict(manifest_path=str(wheelhouse),manifest_sha256=sha(wheelhouse)),
        no_automatic_retry=True,no_automatic_next_stage=True,existing_phase_cap_seconds=14400,new_round_budget_created=False)
    wheel_files(proposal)
    for task,account in accounts.items():
        spec=manifest['tasks'][task];capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),task,spec['checkpoint_sha256'])
        rows=candidates(capsule,task)
        for c in rows:
            if not rate_constraint(capsule,c)['valid']:raise ValueError('Registered gain8 schedule exceeds native domain; no clipping or TEST tuning')
        plan=make_plan(capsule,task,rows);used,attempts=previous_costs(round_id,account);budget=min(3600,int(14400-used))
        forecast=450+32*len(plan['batches'])+300
        if budget<forecast:raise ValueError('Remaining existing account budget cannot cover complete comparison and saving')
        proposal['candidates_by_task'][task]=rows;proposal['reference_by_task'][task]=dict(rows[0],mapping_sha256=capsule.cases[rows[0]['evidence_case']]['mapping_sha256'])
        proposal['budgets'][task]=dict(account=account,used_seconds=used,wall_cap_seconds=budget,remaining_phase_seconds=14400-used,
            forecast_seconds=forecast,batches=len(plan['batches']),prior_attempts=attempts)
    output.mkdir(parents=True);write(output/'proposals.json',proposal)
    write(output/'preparation.json',dict(status='prepared_not_submitted',proposal_sha256=sha(output/'proposals.json'),
        design=DESIGN,neurons_per_replica=2000,replicas=20,dt_ms=.1,float_dtype='float64',snn_training=False,
        recurrent_parameters_changed=False,existing_phase_budget_not_reset=True,actual_cuda_still_required_on_each_account=True))
    return proposal


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):parser.add_argument('--'+name,required=True)
    for name in ('bank','wheelhouse','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();r=prepare(a.round_id,a.part,a.bank,a.wheelhouse,a.output)
    print(json.dumps(dict(status='prepared_not_submitted',accounts=r['accounts'],budgets={k:v['wall_cap_seconds'] for k,v in r['budgets'].items()})))
