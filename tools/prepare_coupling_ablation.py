"""Prepare a matched connector/time-scale experiment within the existing cap.

No new intrinsic parameter point, SNN training, human records upload or notebook
submission. All competitors use original Wang dynamics and identical sources,
native seeds and physical slots. Prior failed/successful GPU costs remain.
"""
from pathlib import Path
import argparse,copy,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended import ExtendedCircuit
from behavioral.research.joint_search import BOUNDS,PARAMETER_ORDER,rate_constraint
from tools.build_wang_intrinsic_jobs import previous_costs


def candidates(task):
    common=dict(gain=8.,contrast=1.,circuit=ExtendedCircuit().to_dict())
    if task=='3class':
        rows=[('reference-global-temporal',1000.,8.),('reference-global-temporal',250.,8.),
              ('regional-shared',1000.,8.),('regional-temporal',1000.,8.),('regional-temporal',250.,8.)]
    elif task=='4class':
        rows=[('reference-global-temporal',1000.,8.),('reference-global-temporal',250.,8.),
              ('reference-global-temporal',500.,8.),('reference-global-temporal',1000.,2.),
              ('reference-global-temporal',1000.,16.)]
    else:raise ValueError('Explicit3class/4class task required')
    return [dict(copy.deepcopy(common),id='coupling-'+str(i),evidence_case=name,window_ms=window,gain=gain,
                 proposal='prespecified_matched_coupling_ablation') for i,(name,window,gain) in enumerate(rows)]


def prepare(round_id,part,source_bank,output):
    source_bank,output=map(lambda p:Path(p).resolve(),(source_bank,output))
    if output.exists():raise FileExistsError('Never overwrite a coupling preparation')
    parent=read(source_bank/'manifest.json');selection=read(source_bank/'visual_train_selection.json')
    if (parent['status']!='prepared' or parent['test_training'] or parent['human_data_included']
            or selection['test_used_for_selection'] or selection['human_outcomes_used']):
        raise ValueError('Unchanged visual-TRAIN-only connector hypotheses required')
    phase=ROOT.parent/'work/iterative_human_fit'/round_id
    if not (phase/'continuation.json').is_file():raise ValueError('Existing scientific phase required; do not silently reset budgets')
    costs={}
    for task,account in [('3class','yasharrs'),('4class','yasharrshahir')]:
        used,attempts=previous_costs(round_id,account);remaining=14400-used
        # Five candidates, each two control plus ten image batches. This is the
        # same conservative32s/batch budget bound as existing native builders.
        forecast=450+32*60+300
        if remaining<forecast:raise ValueError('Existing phase budget cannot cover setup,60 batches and saving')
        costs[task]=dict(account=account,used_seconds=used,remaining_seconds=remaining,
                         conservative_complete_forecast_seconds=forecast,prior_attempts=attempts)
    output.mkdir(parents=True);bank=output/'evidence'
    shutil.copytree(source_bank,bank)
    manifest=read(bank/'manifest.json');manifest.update(round_id=round_id,
        parent_sensory_manifest_sha256=sha(source_bank/'manifest.json'),
        parent_sensory_manifest=str(source_bank/'manifest.json'))
    write(bank/'manifest.json',manifest)
    proposal=dict(schema='joint_wang_candidates_v1',round_id=round_id,part=part,circuit_variant='extended_runtime_v2',
        evidence_manifest_sha256=sha(bank/'manifest.json'),parameter_order=PARAMETER_ORDER,search_bounds=BOUNDS.tolist(),
        input_search=dict(gain_range=[2.,16.],gain_scale='fixed_control_values',contrast=[1.],window_ms=[250.,500.,1000.],
                          design='matched controlled contrasts, not a Bayesian acquisition'),
        candidates_by_task={},reference_by_task={},controlled_coupling=True,snn_training=False,human_data_uploaded=False,
        recurrent_parameters_fixed=True,new_unique_intrinsic_parameter_points=0,
        purpose='Separate connector representation and input duration/strength while keeping original recurrent circuit fixed',
        hypothesis_origin='TRAIN-qualified spatial/temporal hypotheses; early-versus-late TRAIN information and failed short-dwell readout motivate input-time-scale controls',
        candidate_selection_uses_TEST_accuracy=False,candidate_selection_uses_human_responses=False,
        downstream_selection='Human grouped internal validation only; no independent new-population test claimed',
        budgets=costs,no_automatic_retry=True,no_automatic_next_stage=True)
    for task,spec in manifest['tasks'].items():
        capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),task,spec['checkpoint_sha256'])
        chosen=candidates(task)
        for c in chosen:
            if ExtendedCircuit.from_dict(c['circuit'])!=ExtendedCircuit():raise ValueError('A purported coupling contrast changed intrinsic dynamics')
            if c['evidence_case'] not in selection['selection'][task]:raise ValueError('A connector was not preregistered by visual TRAIN')
            if not rate_constraint(capsule,c)['valid']:raise ValueError('A sensory rate is outside the native generator domain')
        proposal['candidates_by_task'][task]=chosen
        proposal['reference_by_task'][task]=dict(chosen[0],mapping_sha256=capsule.cases[chosen[0]['evidence_case']]['mapping_sha256'])
    write(output/'proposals.json',proposal)
    write(output/'preparation.json',dict(status='prepared_not_submitted',proposal_sha256=sha(output/'proposals.json'),
        source_bank_sha256=sha(source_bank/'manifest.json'),bank_sha256=sha(bank/'manifest.json'),
        current_phase_budget_not_reset=True,new_intrinsic_parameter_points=0,new_snn_training=False,
        matched_native_seed=1729,replicas=20,neurons_per_replica=2000,dt_ms=.1,float_dtype='float64'))
    return proposal


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):p.add_argument('--'+name,required=True)
    for name in ('source-bank','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.round_id,a.part,a.source_bank,a.output)
    print(json.dumps(dict(status='prepared_not_submitted',counts={k:len(v) for k,v in r['candidates_by_task'].items()},new_intrinsic_points=0)))
