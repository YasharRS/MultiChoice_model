"""Bind the unique backup/collector to the exact submitted global-gain v1."""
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


def read(p):return json.loads(Path(p).read_bytes())


def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')
    return pin(p)


def main():
    d=Path(read(P/'preparation_receipt_01.json')['result']['deployment']['path'])
    doc=read(d);assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    att=read(d.with_name('official_start_attestation.json'))
    assert att['submitted_deployment']==pin(d) and att['is_private'] and att['enable_gpu'] and not att['enable_tpu']
    expected=put(O/'K3_global_gain_expected_request_01.json',dict(
        schema='registered_K3_global_gain_native_request_envelope_v1',native_request=doc['request'],accepted=False))
    paths=[d,d.with_name('local_preparation.json'),d.with_name('official_start_attestation.json'),
        P/'study_registration_01.json',P/'source_preparation_01.json',Path(expected['path']),
        O/'K3_global_gain_packet_review_01/report.json',O/'native_parameter_gate_review_03/report.json',
        R/'research/K3_GLOBAL_SENSORY_GAIN_PROPOSAL_20261119.json',
        O/'K3_gain24_CPU_fixture_01/technical_receipt.json',
        O/'K3_half_tau24_independent_review_02/report.json',
        O/'K3_cowdog24p_independent_review_01/report.json',R/'tools/registered_cowdog24_gain_contract.py']
    paths+=sorted((R/'tools').glob('*shared_half_globalgain*.py'))
    reg=dict(schema='exact_shared_half_globalgain_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(d),ref=doc['job']['kernel_slug'],finalizer=pin(R/'tools/finalize_shared_half_globalgain.py'),
        observer=str(O/'K3_global_gain_observer_01/controller.json'),expected_request=expected,
        output=str(O/'K3_global_gain_finalizer_01'),bindings=[pin(x) for x in paths],
        repo=str(R),approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),
        lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),
        coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        half_support=pin(I/'half_rank_one_preparation_01/half_rank_one_support_01.py'),
        maximum_local_numerical_workers=2,threads_per_worker=1,
        additional_prior_cost_ledger=read(O/'K3_cowdog24p_independent_review_01/report.json')['cost_ledger'],
        parent_holds_no_numerical_slot=True,scoped_intervention='Candidate global DATA gain.5, all class ratios and tauE24 retained; raw full540 pairedR1 only.',
        independently_passed_actual_uploaded_parameter_guard=True,accepted=False,automatic_submissions=0)
    output=put(O/'K3_global_gain_finalization_plan_01.json',reg)
    print(json.dumps(dict(registration=output,deployment=pin(d),submissions=0)))


if __name__=='__main__':main()
