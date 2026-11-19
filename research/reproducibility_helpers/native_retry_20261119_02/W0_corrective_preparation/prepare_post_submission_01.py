"""Bind the corrected exact-v1 executor to unique retention and collection."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def main():
    receipt=json.loads((P/'preparation_receipt_01.json').read_bytes())
    d=Path(receipt['result']['deployment']['path']);doc=json.loads(d.read_bytes())
    assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    att=json.loads(d.with_name('official_start_attestation.json').read_bytes())
    assert att['submitted_deployment']==pin(d) and att['is_private'] and att['enable_gpu'] and not att['enable_tpu']
    study=json.loads((P/'study_registration_01.json').read_bytes())
    files=[d,d.with_name('local_preparation.json'),d.with_name('official_start_attestation.json'),
        O/'W0_sensory_variance_request_01.json',P/'study_registration_01.json',
        O/'W0_sensory_variance_CPU_fixture_01/technical_receipt.json',
        O/'W0_sensory_variance_proposal_review_03/report.json',O/'W0_sensory_variance_fixed_packet_review_01/report.json',
        O/'native_parameter_gate_review_03/report.json',O/'W0_sensory_variance_failure_01/cost_ledger.json',
        I/'cpu_terminal_stage_lifecycle_02.py',I/'finalize_actual_K3_jointLP02_terminal_cpu_01.py']
    files+=sorted((R/'tools').glob('*w0_sensory_variance*.py'))
    reg=dict(schema='exact_W0_sensory_variance_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(d),ref=doc['job']['kernel_slug'],finalizer=pin(R/'tools/finalize_w0_sensory_variance_fixed.py'),
        observer=str(O/'W0_sensory_variance_fixed_observer_01/controller.json'),lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),
        repo=str(R),approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),
        coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        expected_request=pin(O/'W0_sensory_variance_request_01.json'),output=str(O/'W0_sensory_variance_fixed_finalizer_01'),
        maximum_local_numerical_workers=2,threads_per_worker=1,bindings=[pin(x) for x in files],
        accepted=False,automatic_next_submission=False,scientific_intervention_declared_in_full_request=True,
        source_files_frozen_until_all_controllers_terminal=True,additional_prior_cost_ledger=study['additional_prior_cost_ledger'],
        technical_retry_preserves_identical_scientific_point=True)
    out=O/'W0_sensory_variance_fixed_finalization_plan_01.json'
    with out.open('x',encoding='utf8',newline='\n') as stream:json.dump(reg,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(registration=pin(out),deployment=pin(d))))


if __name__=='__main__':main()
