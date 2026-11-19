"""Fresh technical namespace: preserve every registered physical multiplier bit."""
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P = Path(__file__).resolve().parent

def pin(path):
    raw=Path(path).read_bytes()
    return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def write(path,source):
    compile(source,str(path),'exec')
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:stream.write(source)

def replace(source,old,new,count=1):
    assert source.count(old)==count,(old,source.count(old))
    return source.replace(old,new)

def main():
    cause=json.loads((P/'portable_gain_cause_review_01.json').read_bytes())
    assert cause['status']=='cause_verified' and cause['ULP_difference']==1
    registry=(P/'registered_cowdog24_gains.json').read_text(encoding='utf8')
    registry_sha=hashlib.sha256(registry.encode()).hexdigest()
    constant_source='''"""Exact registered gain values, independent of platform exp implementation.

Strict identity validation remains unchanged. For the three declared vectors,
the original registered float64 values are returned verbatim. Other vectors
retain the original implementation and all range/shape/finite checks.
"""
import copy,hashlib,json
from tools import filtered_wang_native as original
'''+f'REGISTRY_TEXT={registry!r}\nREGISTRY_SHA256={registry_sha!r}\n'+'''
assert hashlib.sha256(REGISTRY_TEXT.encode()).hexdigest()==REGISTRY_SHA256
REGISTRY=json.loads(REGISTRY_TEXT)
_ORIGINAL=getattr(original.gain_spec,'_registered_original',original.gain_spec)

def registered_gain_spec(coordinates,n_choices):
    result=_ORIGINAL(coordinates,n_choices)
    for fixed in REGISTRY['fixed_specs']:
        if len(fixed['class_log_gains'])==n_choices and fixed['coordinates']==result['coordinates']:
            # Keep every original metadata/shape/range/finite condition. The
            # platform's independently rounded exp is not the physical input.
            assert {k:v for k,v in result.items() if k!='multipliers'}=={k:v for k,v in fixed.items() if k!='multipliers'}
            return copy.deepcopy(fixed)
    return result

registered_gain_spec._registered_original=_ORIGINAL

def install():
    assert original.gain_spec in (_ORIGINAL,registered_gain_spec),'Unexpected gain implementation'
    original.gain_spec=registered_gain_spec
'''
    contract=R/'tools/registered_cowdog24_gain_contract.py'
    write(contract,constant_source)
    created=[dict(created=pin(contract),registry=pin(P/'registered_cowdog24_gains.json'))]
    for stem in ['shared_half_cowdog24_native','shared_half_cowdog24_hosted_entry','prepare_shared_half_cowdog24',
                 'collect_shared_half_cowdog24','watch_shared_half_cowdog24','finalize_shared_half_cowdog24']:
        previous=R/'tools'/(stem+'.py')
        current=R/'tools'/(stem.replace('cowdog24','cowdog24p')+'.py')
        source=previous.read_text(encoding='utf8').replace('cowdog24','cowdog24p')
        source=source.replace('exploratory_fixed_half_head_CowDog_identification_tau24_R1',
            'exploratory_fixed_half_head_CowDog_identification_tau24_registered_floats_R1')
        if stem=='shared_half_cowdog24_native':
            source=replace(source,'from __future__ import annotations\n',
                'from __future__ import annotations\nfrom tools.registered_cowdog24_gain_contract import install,REGISTRY_SHA256\ninstall()\n')
            source=replace(source,"'correction_proposal_sha256'}","'correction_proposal_sha256','registered_gain_registry_sha256'}")
            source=replace(source,"request['correction_proposal_sha256']==PROPOSAL_SHA256",
                "request['correction_proposal_sha256']==PROPOSAL_SHA256 and request['registered_gain_registry_sha256']==REGISTRY_SHA256")
        if stem=='prepare_shared_half_cowdog24':
            source=replace(source,'correction_proposal_sha256=worker.PROPOSAL_SHA256)',
                'correction_proposal_sha256=worker.PROPOSAL_SHA256,registered_gain_registry_sha256=worker.REGISTRY_SHA256)')
            marker='    namespace=dict(old.__globals__,__file__=__file__,ROOT=ROOT,worker=native,fixture=fixture,half=half)'
            addition='''    registry_marker='    overlays["decision/sized_kinetic_validation.py"]=fixture.overlay('
    source=replace(source,registry_marker,'    overlays["tools/registered_cowdog24_gain_contract.py"]=(local/"registered_cowdog24_gain_contract.py").read_bytes()\\n'+registry_marker)
'''
            source=replace(source,marker,addition+marker)
        if stem=='collect_shared_half_cowdog24':
            marker='        adapted[name]=source;exec(compile(source,__file__+\':\'+name,\'exec\'),ns)'
            addition='''        if name=='expected_overlay':
            registry_marker='    result["decision/sized_kinetic_validation.py"]=fixture.overlay('
            source=replace(source,registry_marker,'    result["tools/registered_cowdog24_gain_contract.py"]=(ROOT/"tools/registered_cowdog24_gain_contract.py").read_bytes()\\n'+registry_marker)
'''
            source=replace(source,marker,addition+marker)
        write(current,source)
        created.append(dict(original=pin(previous),created=pin(current)))
    fixture=R/'tools/shared_half_cowdog24_fixture.py'
    updated=R/'tools/shared_half_cowdog24p_fixture.py'
    with updated.open('xb') as stream:stream.write(fixture.read_bytes())
    created.append(dict(original=pin(fixture),created=pin(updated),byte_identical=True))
    tests=(P/'test_shared_half_cowdog24_01.py').read_text(encoding='utf8').replace('cowdog24','cowdog24p')
    tests=replace(tests,'correction_proposal_sha256=n.PROPOSAL_SHA256)',
        'correction_proposal_sha256=n.PROPOSAL_SHA256,registered_gain_registry_sha256=n.REGISTRY_SHA256)')
    tests=tests.replace("if __name__=='__main__':unittest.main()\n",'')
    tests+='''
class RegisteredFloatChecks(unittest.TestCase):
    def test_actual_Linux_one_ULP_recomputation_cannot_change_a_physical_multiplier(self):
        from unittest.mock import patch
        from tools import registered_cowdog24_gain_contract as contract
        from tools import filtered_wang_native as base
        exp=np.exp
        def linux_exp(values):
            values=np.asarray(values)
            output=exp(values)
            return np.where(values==-.01,float.fromhex('0x1.fae7cfd2b9cfdp-1'),output)
        with patch.object(base.np,'exp',linux_exp):
            self.assertEqual(contract._ORIGINAL([-.01,.06],3)['multipliers'][0],float.fromhex('0x1.fae7cfd2b9cfdp-1'))
            actual=n.class_gain_specs()['candidate']
            self.assertEqual(actual['multipliers'][0].hex(),'0x1.fae7cfd2b9cfep-1')
            n.validate_request(request())
            base.validate_gain_spec(actual,3)
            bad=copy.deepcopy(actual);bad['multipliers'][0]=float.fromhex('0x1.fae7cfd2b9cfdp-1')
            with self.assertRaises(ValueError):base.validate_gain_spec(bad,3)
    def test_undeclared_coordinate_vectors_keep_original_strict_behavior(self):
        from tools import registered_cowdog24_gain_contract as contract
        from tools import filtered_wang_native as base
        self.assertEqual(base.gain_spec([.123,-.031],3),contract._ORIGINAL([.123,-.031],3))
    def test_registry_hash_is_part_of_the_full_request_identity(self):
        value=request();value['registered_gain_registry_sha256']='0'*64
        with self.assertRaises(ValueError):n.validate_request(value)

if __name__=='__main__':unittest.main()
'''
    write(P/'test_shared_half_cowdog24p_01.py',tests)
    preparation=(P/'register_and_prepare_cowdog24_01.py').read_text(encoding='utf8').replace('cowdog24','cowdog24p')
    preparation=replace(preparation,"sp=P/'study_registration_01.json'","sp=P/'study_registration_02.json'")
    preparation=replace(preparation,"put(P/'preparation_receipt_01.json'","put(P/'preparation_receipt_02.json'")
    marker='local_CPU_fixture_reused_without_new_simulation=True,'
    addition="technical_retry=True,cause_verified_before_retry=pin(P/'portable_gain_cause_review_01.json'),\n        registered_gain_registry=pin(P/'registered_cowdog24_gains.json'),exact_failed_attempt_class_gain_values_preserved=True,\n        "
    preparation=replace(preparation,marker,addition+marker)
    write(P/'register_and_prepare_cowdog24p_01.py',preparation)
    result=dict(schema='fresh_CowDog24_registered_float_worker_source_v1',source=pin(Path(__file__)),
        cause=pin(P/'portable_gain_cause_review_01.json'),sources=created,
        original_live_W0_and_failed_K3_files_unchanged=True,scientific_parameter_values_unchanged=True,
        strict_identity_not_replaced_by_tolerance=True,new_fits=0,remote_submissions=0,accepted=False)
    path=P/'portable_worker_sources_01.json'
    with path.open('x',encoding='utf8',newline='\n') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(receipt=pin(path),new_source_files=len(created),remote_submissions=0)))

if __name__=='__main__':
    main()
