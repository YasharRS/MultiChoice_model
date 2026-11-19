"""Bind the new exact R1 once to the reviewed backup and CPU lifecycle."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B/'output/filtered_wang_fit_20261118_01'
I = B/'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent
OLDP = B/'work/K3_gain24_native_preparation_01'
OLDD = B/'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def put(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    return pin(path)

def main():
    D = Path(read(P/'preparation_receipt_02.json')['result']['deployment']['path'])
    doc = read(D)
    attestation = read(D.with_name('official_start_attestation.json'))
    assert doc['status'] == 'exact_private_v1' and doc['submission']['version_number'] == 1
    assert attestation['submitted_deployment'] == pin(D)
    assert attestation['is_private'] and attestation['enable_gpu'] and attestation['enable_tpu'] is False
    expected = O/'K3_cowdog24p_expected_request_01.json'
    request_pin = put(expected, dict(schema='registered_K3_cowdog24p_native_request_envelope_v1',
        native_request=doc['request'], accepted=False))
    reg = read(O/'K3_gain24_finalization_plan_02.json')
    explicit = {
        str(O/'K3_gain24_expected_request_01.json'):expected,
        str(OLDP/'study_registration_01.json'):P/'study_registration_02.json',
        str(R/'research/K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json'):R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json',
        str(I/'K3_gain24_packet_review_01.json'):I/'K3_cowdog24p_packet_review_02.json'}
    bindings = []
    for receipt in reg['bindings']:
        path = Path(receipt['path'])
        if str(path) in explicit:
            path = explicit[str(path)]
        elif path.is_relative_to(OLDD.parent):
            path = D.parent/str(path.relative_to(OLDD.parent)).replace('gain24','cowdog24p')
        elif path.parent == R/'tools' and 'gain24' in path.name:
            path = path.with_name(path.name.replace('gain24','cowdog24p'))
        bindings.append(pin(path))
    extras = [D, D.with_name('local_preparation.json'), D.with_name('official_start_attestation.json'),
        P/'study_registration_02.json', expected,
        I/'K3_cowdog24p_packet_review_02.json', O/'K3_gain24_independent_review_01/report.json',
        R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json']
    extras += [R/'tools/registered_cowdog24_gain_contract.py',P/'portable_gain_cause_review_01.json',P/'registered_cowdog24_gains.json']
    present = {row['path'] for row in bindings}
    bindings += [pin(path) for path in extras if str(path.resolve()) not in present]
    reg.update(schema='exact_shared_half_cowdog24p_postprocessing_registration_v1',
        registered_at=datetime.now(timezone.utc).isoformat(), deployment=pin(D), ref=doc['job']['kernel_slug'],
        finalizer=pin(R/'tools/finalize_shared_half_cowdog24p.py'),
        observer=str(O/'K3_cowdog24p_observer_01/controller.json'), expected_request=request_pin,
        output=str(O/'K3_cowdog24p_finalizer_01'), bindings=bindings,
        scoped_intervention='One independent Cow/Dog shared-strength response probe at fixedtau24. Original negative direction is not repeated.',
        additional_prior_cost_ledger=read(O/'K3_gain24_independent_review_01/report.json')['cost_ledger'],
        bootstrap_reporting_accessor_repair_preregistered_and_packet_verified=True,
        technical_retry_cause=pin(P/'portable_gain_cause_review_01.json'),strict_registered_multipliers_preserve_failed_attempt_values=True,
        accepted=False, automatic_submissions=0)
    result = put(O/'K3_cowdog24p_finalization_plan_01.json', reg)
    print(json.dumps(dict(registration=result, ref=reg['ref'], submissions=0)))

if __name__ == '__main__':
    main()
