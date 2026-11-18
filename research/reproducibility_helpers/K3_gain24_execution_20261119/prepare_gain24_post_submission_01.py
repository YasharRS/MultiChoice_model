"""Bind exactly one submitted gain24 watcher and terminal CPU collector."""
import copy,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent';P=Path(__file__).resolve().parent
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
D=B/'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'
OLD=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
OP=B/'work/K3_half_timing_native_preparation_01'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
    return pin(p)
def main():
    doc=read(D);att=D.with_name('official_start_attestation.json');proof=read(att)
    assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1 and proof['submitted_deployment']==pin(D)
    assert proof['enable_gpu'] is True and proof['enable_tpu'] is False and proof['is_private'] is True
    expected=copy.deepcopy(read(O/'K3_half_tau24_expected_request_01.json'));expected['native_request']=doc['request']
    request=O/'K3_gain24_expected_request_01.json';rp=put(request,expected)
    reg=copy.deepcopy(read(O/'K3_half_tau24_finalization_plan_01.json'))
    mapping={str(OLD.resolve()):D,str(OLD.with_name('local_preparation.json').resolve()):D.with_name('local_preparation.json'),
        str(OLD.with_name('official_start_attestation.json').resolve()):att,
        str((O/'K3_half_tau24_expected_request_01.json').resolve()):request,
        str((OP/'study_registration_01.json').resolve()):P/'study_registration_01.json',
        str((I/'K3_half_timing_packet_review_01.json').resolve()):I/'K3_gain24_packet_review_01.json'}
    for old,new in [('fixed_half_head_timing_native.py','shared_half_gain24_native.py'),('fixed_half_head_timing_fixture.py','shared_half_gain24_fixture.py'),
        ('fixed_half_head_timing_hosted_entry.py','shared_half_gain24_hosted_entry.py'),('prepare_fixed_half_head_timing.py','prepare_shared_half_gain24.py'),
        ('collect_fixed_half_head_timing.py','collect_shared_half_gain24.py'),('watch_fixed_half_head_timing.py','watch_shared_half_gain24.py'),
        ('finalize_fixed_half_head_timing.py','finalize_shared_half_gain24.py')]:mapping[str((R/'tools'/old).resolve())]=R/'tools'/new
    bindings=[pin(mapping[str(Path(p['path']).resolve())]) if str(Path(p['path']).resolve()) in mapping else p for p in reg['bindings']]
    required=[pin(R/'research/K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json'),pin(I/'K3_gain24_packet_review_01.json'),
        pin(O/'K3_gain24_CPU_fixture_01/technical_receipt.json'),pin(O/'K3_half_tau24_independent_review_02/report.json'),
        pin(R/'tools/fixed_half_head_timing_fixture.py')]
    already={p['path'] for p in bindings};bindings += [p for p in required if p['path'] not in already]
    reg.update(schema='exact_shared_gain24_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(D),ref=doc['job']['kernel_slug'],finalizer=pin(R/'tools/finalize_shared_half_gain24.py'),
        observer=str(O/'K3_gain24_observer_01/controller.json'),expected_request=rp,output=str(O/'K3_gain24_finalizer_01'),bindings=bindings,
        scoped_intervention='Same half-head base evidence and tau24; only one declared shared class-strength vector differs.',
        source_files_frozen_until_all_bound_workers_terminal=True,automatic_submissions=0,accepted=False)
    dest=O/'K3_gain24_finalization_plan_01.json';proof=put(dest,reg)
    print(json.dumps(dict(registration=proof,ref=reg['ref'],collector_runs_only_after_complete_preserved_terminal=True)))
if __name__=='__main__':main()
