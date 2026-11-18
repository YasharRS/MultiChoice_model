"""Bind fresh YPK backup/collection paths after exact server attestation."""
import copy,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
D=B/'work/K3_half_tau24_R1_YPK_01/yasharkhiabanian/t11-half-time-ef1c944f2507/deployment.json'
OLD=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
    return pin(p)
def main():
    doc=read(D);att=D.with_name('official_start_attestation.json');server=read(att)
    assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1 and server['submitted_deployment']==pin(D)
    assert server['is_private'] and server['enable_gpu'] and server['source_fingerprint']==doc['source_fingerprint']
    expected=copy.deepcopy(read(O/'K3_half_tau24_expected_request_01.json'));expected['native_request']=doc['request']
    reqpath=O/'K3_half_tau24_YPK_expected_request_01.json';reqpin=put(reqpath,expected)
    reg=copy.deepcopy(read(O/'K3_half_tau24_finalization_plan_01.json'))
    replacements={
        str(OLD.resolve()):D,
        str(OLD.with_name('local_preparation.json').resolve()):D.with_name('local_preparation.json'),
        str(OLD.with_name('official_start_attestation.json').resolve()):att,
        str((O/'K3_half_tau24_expected_request_01.json').resolve()):reqpath,
        str((P/'study_registration_01.json').resolve()):P/'study_YPK_queue_hedge_01.json',
        str((I/'K3_half_timing_packet_review_01.json').resolve()):I/'K3_half_timing_YPK_packet_review_01.json',
    }
    reg['bindings']=[pin(replacements[str(Path(x['path']).resolve())]) if str(Path(x['path']).resolve()) in replacements else x for x in reg['bindings']]
    reg['bindings'] += [pin(P/'YPK_queue_hedge_authorization_01.json'),pin(P/'watch_timing_queue_sparingly_01.py'),pin(P/'resume_timing_observer_queue_aware_02.py')]
    reg.update(registered_at=datetime.now(timezone.utc).isoformat(),deployment=pin(D),ref=doc['job']['kernel_slug'],
        observer=str(O/'K3_half_tau24_YPK_observer_01/controller.json'),expected_request=reqpin,output=str(O/'K3_half_tau24_YPK_finalizer_01'),
        explicit_extra_same_seed_job=pin(P/'YPK_queue_hedge_authorization_01.json'),
        duplicate_measurements_not_extra_repetitions=True,prior_Armin_run_remains=True,accepted=False)
    dest=O/'K3_half_tau24_YPK_finalization_plan_01.json';proof=put(dest,reg)
    print(json.dumps(dict(finalization_registration=proof,observer=reg['observer'],ref=reg['ref'],submissions=0)))
if __name__=='__main__':main()
