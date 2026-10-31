"""New matched intrinsic experiment using an already validated private source.

Not a retry: the previous causal connector experiment finished and failed the
human-fit criteria. This registered five-point perturbation changes three real
Wang parameters with a fixed visual-TRAIN-nominated K4 connector/input. Source
code, frozen SNN, environment and native controls are reused byte for byte.
"""
from pathlib import Path
import argparse,ast,base64,copy,json,sys,zlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,write,sha
from bridge.evidence_capsule import EvidenceCapsule
from behavioral.research.connector_plan import make_plan
from behavioral.research.joint_search import features,rate_constraint
from decision.extended import ExtendedCircuit
from tools.build_wang_intrinsic_jobs import previous_costs


def candidates(case):
    values=[{},dict(w_plus=1.5),dict(inhibition_scale=1.1),dict(tau_nmda_ms=125.),
            dict(w_plus=1.5,inhibition_scale=1.1,tau_nmda_ms=125.)]
    return [dict(id='coupling-'+str(i),evidence_case=case,gain=8.,contrast=1.,window_ms=1000.,
        circuit=ExtendedCircuit(**parameters).to_dict(),proposal='prespecified_one_factor_and_combined_intrinsic_perturbation') for i,parameters in enumerate(values)]


def replace_job(source,job):
    """Replace only the literal JOB assignment; preserve the executed source."""
    tree=ast.parse(source);assignments=[node for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='JOB' for t in node.targets)]
    if len(assignments)!=1:raise ValueError('Exactly one explicit notebook JOB binding required')
    node=assignments[0];lines=source.splitlines(keepends=True)
    encoded=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
    lines[node.lineno-1:node.end_lineno]=['JOB=json.loads(zlib.decompress(base64.b64decode('+repr(encoded)+')))\n']
    updated=''.join(lines);ast.parse(updated);return updated


def prepare(source_jobs,source_state,previous_comparison,part):
    source_jobs,source_state,previous_comparison=map(Path,(source_jobs,source_state,previous_comparison))
    original=read(source_jobs);state=read(source_state);previous=read(previous_comparison)
    if len(original['jobs'])!=1:raise ValueError('One exact completed source notebook required')
    old=original['jobs'][0];saved=state['jobs'][old['job']]
    if (old['tasks']!=['4class'] or old['account']!='yshahir' or saved.get('status')!='COMPLETE' or saved.get('version_number')!=1
            or saved.get('ref')!=old['kernel_slug'] or previous['status']!='complete_verified'
            or any(previous['tasks']['4class']['within_human_bounds'].values())):
        raise ValueError('Completed K4 source and failed all-component human comparison required')
    inventory=read(source_state.parent/'artifact_inventory'/(old['job']+'.json'))
    proof_path=source_state.parent/'verified_causal/comparison.json';proof=read(proof_path)
    if (not inventory.get('backup_complete') or proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(source_jobs)
            or proof['deployment_sha256']!=sha(source_state.parent/'deployment_causal_frozen.json')
            or proof['jobs'][0]['inventory_sha256']!=sha(source_state.parent/'artifact_inventory'/(old['job']+'.json'))
            or sha(old['bundle_path'])!=old['bundle_sha256']):raise ValueError('Exact native proof, complete backups and unchanged source required')
    if not part or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in part):raise ValueError('Safe stage name required')
    run_id=old['round_id']+'-'+part;prepared=ROOT/'dist/kaggle_parallel_vision'/run_id;work=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    if prepared.exists() or work.exists():raise FileExistsError('Never overwrite or duplicate a prepared native stage')
    used,attempts=previous_costs(old['round_id'],old['account']);budget=min(3600,int(14400-used))
    bank_path=Path(old['evidence_origin_manifest']);bank=read(bank_path)
    capsule=EvidenceCapsule(bank_path.parent,sha(bank_path),'4class',old['expected_checkpoint_sha256']['4class'])
    # The first locked nominee was selected by the earlier visual-TRAIN study,
    # not by the preceding human outer-fold accuracy or confidence results.
    lock=read(bank_path.parent/'visual_train_selection.json')
    case=next(name for name in lock['selection']['4class'] if name!='reference-global-temporal')
    if lock['test_used_for_selection'] or lock['human_outcomes_used']:raise ValueError('Visual TRAIN nominee required')
    chosen=candidates(case)
    for row in chosen:
        features(row,sorted(capsule.cases))
        if not rate_constraint(capsule,row)['valid']:raise ValueError('Actual sensory rate domain exceeded')
    plan=make_plan(capsule,'4class',chosen);forecast=450+45*len(plan['batches'])+300
    if budget<forecast:raise ValueError('Existing account cap cannot cover setup, measured-scale batches and saving')
    job=copy.deepcopy(old);name='wang-4c-'+part
    if len(name+'-'+old['round_id'])>50:raise ValueError('Notebook slug exceeds limit')
    folder=prepared/name;folder.mkdir(parents=True);work.mkdir(parents=True)
    for key in ('controlled_coupling','controlled_coupling_design','source_transfer_review','new_unique_intrinsic_parameter_points','notebook_sha256'):
        job.pop(key,None)
    job.update(job=name,run_id=run_id,directory=str(folder.resolve()),kernel_slug=old['account']+'/'+name+'-'+old['round_id'],
        native_plan=plan,wall_seconds=budget,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        requested_machine_shape='NvidiaTeslaT4',recurrent_fitting=True,new_unique_intrinsic_parameter_points=4,
        sensory_parameters_fitted=False,controlled_intrinsic=True,
        varied_intrinsic_dimensions=['w_plus','inhibition_scale','tau_nmda_ms'],
        fixed_intrinsic_dimensions=['background_scale','selective_recurrence_scale','excitatory_tau_ms'],
        input_search=dict(gain=[8.],contrast=[1.],window_ms=[1000.],evidence_case=[case],design='Input fixed; three genuine intrinsic perturbations and their combination'),
        joint_reference=dict(chosen[0],mapping_sha256=capsule.cases[case]['mapping_sha256']),
        family='Matched w_plus / inhibition / NMDA perturbations; frozen TRAIN connector and input',
        new_round_reason='Follow failed causal human comparison within the SAME phase/account cap; five matched actual full-Wang settings, not a retry',
        reference_scope='Original recurrent Wang with this same visual-TRAIN nominated memory connector; historical global reference remains separate',
        no_automatic_retry=True,no_automatic_next_stage=True,snn_training=False,human_data_uploaded=False)
    source_reuse=dict(source_ref=old['kernel_slug'],source_version=1,source_jobs_sha256=sha(source_jobs),
        bundle_sha256=old['bundle_sha256'],private_input=old['bundle_input'],prior_native_proof=str(proof_path.resolve()),
        prior_native_proof_sha256=sha(proof_path),no_source_code_changes=True,no_new_dataset=True)
    job['immutable_runtime_reuse']=source_reuse
    notebook=nbformat.read(Path(old['directory'])/'wang_robust.ipynb',as_version=4)
    codes=[c for c in notebook.cells if c.cell_type=='code']
    if len(codes)!=2:raise ValueError('Expected reviewed bootstrap/execution pair')
    codes[0].source=replace_job(codes[0].source,job)
    notebook.cells[0].source='# Full Wang / four choices / matched intrinsic tuning\nFive prespecified settings: original, lower w_plus, stronger inhibition, slower NMDA, and their combination. Same TRAIN-selected memory connector; gain8, contrast1,1000ms fixed.20 independent full2000-neuron circuits per batch. No SNN training or human data upload. Existing4-hour phase cap retained; notebook cap1hour. Same previously validated private runtime bundle.'
    for cell in codes:cell.outputs=[];cell.execution_count=None;ast.parse(cell.source)
    target=folder/'wang_robust.ipynb';nbformat.write(notebook,target);job['notebook_sha256']=sha(target)
    metadata=read(Path(old['directory'])/'kernel-metadata.json');metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],machine_shape='NvidiaTeslaT4')
    if not metadata['is_private'] or metadata['dataset_sources']!=[old['bundle_input']['ref']]:raise ValueError('Private source identity changed')
    write(folder/'kernel-metadata.json',metadata);write(folder/'job-spec.json',job)
    manifest=dict(original,run_id=run_id,jobs=[job],source_reuse=source_reuse)
    write(prepared/'jobs_manifest.json',manifest)
    upload_path=source_state.parent/'source_uploads'/(old['job']+'.json');upload=read(upload_path)
    if upload.get('status')!='ready_private_v1' or upload['bundle_sha256']!=old['bundle_sha256']:raise ValueError('Existing private source was not verified ready')
    write(work/'source_uploads'/(name+'.json'),dict(upload,reused_from=str(upload_path.resolve()),new_upload=False))
    protocol=dict(schema='targeted_intrinsic_stage_v1',status='prepared_not_submitted',round_id=old['round_id'],code_sha256=sha(__file__),
        jobs=str((prepared/'jobs_manifest.json').resolve()),jobs_sha256=sha(prepared/'jobs_manifest.json'),state=str((work/'deployment.json').resolve()),
        previous_human_comparison=str(previous_comparison.resolve()),previous_human_comparison_sha256=sha(previous_comparison),
        candidates=chosen,proposed_from='Prespecified dynamical hypotheses; full spiking measurements still required; no surrogate result accepted',
        source_reuse=source_reuse,forecast_seconds=forecast,wall_cap_seconds=budget,used_phase_seconds=used,phase_cap_seconds=14400,
        new_round_budget_created=False,native_repeats_per_image=1,noisy_images_per_candidate=200,planned_batches=len(plan['batches']),
        full_stimulus_evaluation=False,neural_confirmation_required=True,no_automatic_retry=True,goal_complete=False)
    write(work/'protocol.json',protocol);return protocol


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source-jobs','source-state','previous-comparison'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--part',required=True);a=p.parse_args();r=prepare(a.source_jobs,a.source_state,a.previous_comparison,a.part)
    print(json.dumps(dict(status=r['status'],jobs=r['jobs'],state=r['state'],planned_batches=r['planned_batches'],forecast_seconds=r['forecast_seconds'],used_phase_seconds=r['used_phase_seconds'])))
