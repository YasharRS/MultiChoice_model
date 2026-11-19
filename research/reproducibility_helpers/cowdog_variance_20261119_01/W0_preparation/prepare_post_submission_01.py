"""Bind the unique submitted variance run to preservation and native review."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def main():
    prepared=json.loads((P/'native_preparation_receipt_02.json').read_bytes())
    D=Path(prepared['result']['deployment']['path']);doc=json.loads(D.read_bytes())
    assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    attest=json.loads(D.with_name('official_start_attestation.json').read_bytes())
    assert attest['submitted_deployment']==pin(D) and attest['is_private'] and attest['enable_gpu'] and attest['enable_tpu'] is False
    files=[D,D.with_name('local_preparation.json'),D.with_name('official_start_attestation.json'),
        O/'W0_sensory_variance_request_01.json',P/'native_study_registration_02.json',
        P/'scientific_probe_plan_01.json',P/'CPU_fixture_registration_01.json',
        O/'W0_sensory_variance_CPU_fixture_01/technical_receipt.json',
        O/'W0_sensory_variance_proposal_review_03/report.json',O/'W0_sensory_variance_packet_review_01/report.json',
        I/'cpu_terminal_stage_lifecycle_02.py',I/'finalize_actual_K3_jointLP02_terminal_cpu_01.py',
        *[R/'tools'/name for name in ['w0_sensory_variance_contract.py','w0_sensory_variance_gpu.py',
            'w0_sensory_variance_fixture.py','w0_sensory_variance_hosted_entry.py','collect_w0_sensory_variance.py',
            'finalize_w0_sensory_variance.py','watch_w0_sensory_variance.py',
            'intrinsic_filtered_wang_gpu.py','intrinsic_filtered_wang_native.py','intrinsic_filtered_wang_hosted_entry.py']]]
    study=json.loads((P/'native_study_registration_02.json').read_bytes())
    reg=dict(schema='exact_W0_sensory_variance_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(D),ref=doc['job']['kernel_slug'],finalizer=pin(R/'tools/finalize_w0_sensory_variance.py'),
        observer=str(O/'W0_sensory_variance_observer_01/controller.json'),lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),
        repo=str(R),approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),
        coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        expected_request=pin(O/'W0_sensory_variance_request_01.json'),output=str(O/'W0_sensory_variance_finalizer_01'),
        maximum_local_numerical_workers=2,threads_per_worker=1,bindings=[pin(p) for p in files],
        accepted=False,automatic_next_submission=False,scientific_intervention_declared_in_full_request=True,
        source_files_frozen_until_both_controllers_terminal=True,additional_prior_cost_ledger=study['additional_prior_cost_ledger'])
    path=O/'W0_sensory_variance_finalization_plan_01.json'
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(reg,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(registration=pin(path),ref=reg['ref'])))


if __name__=='__main__':main()
