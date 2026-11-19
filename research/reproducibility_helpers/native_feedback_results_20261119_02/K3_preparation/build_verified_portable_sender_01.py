"""Send only after the repaired source passes the actual Kaggle runtime guard."""
import hashlib,json
from pathlib import Path

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
P=Path(__file__).resolve().parent

def main():
    old=json.loads((P/'preparation_receipt_01.json').read_bytes())['result']['deployment']['path']
    new=json.loads((P/'preparation_receipt_02.json').read_bytes())['result']['deployment']['path']
    source=(P/'submit_registered_cowdog24_once_01.py').read_text(encoding='utf8')
    old_rel=Path(old).relative_to(B).as_posix();new_rel=Path(new).relative_to(B).as_posix()
    assert source.count(old_rel)==1
    source=source.replace(old_rel,'__PORTABLE_NATIVE_DEPLOYMENT__')
    source=source.replace('cowdog24','cowdog24p').replace('__PORTABLE_NATIVE_DEPLOYMENT__',new_rel)
    assert source.count('K3_cowdog24p_packet_review_01.json')==1
    source=source.replace('K3_cowdog24p_packet_review_01.json','K3_cowdog24p_packet_review_02.json')
    marker='def main():\n'
    assert source.count(marker)==1
    guard='''def main():
    cause=read(P/'portable_gain_cause_review_01.json')
    assert cause['status']=='cause_verified' and cause['ULP_difference']==1
    probe=P/'exact_environment_diagnostic_02'
    state=read(probe/'submission_state.json')
    assert state['official_source_verified'] and state['prepared_scientific_deployment']==pin(D)
    inventory=read(probe/'artifact_inventory'/(state['job']['job']+'.json'))
    assert inventory['ref']==state['job']['kernel_slug'] and inventory['version_number']==1 and inventory['session_status']=='COMPLETE' and inventory['backup_complete']
    for item in inventory['files']:
        receipt=pin(item['local_path']);assert receipt['sha256']==item['sha256'] and receipt['bytes']==item['size_bytes']
    records=[item for item in inventory['files'] if item['name']=='wang_fit/contract_diagnostic.json'];assert len(records)==1
    proof=read(records[0]['local_path'])
    assert proof['numpy_version']=='2.1.3' and proof['full_strict_registered_validator_passed'] and all(proof['checks'].values())
    assert proof['gain_differences']==proof['parameter_differences']==[] and proof['new_native_DATA_paths']==0
    assert proof['registered_gain_registry_sha256']==read(D)['request']['registered_gain_registry_sha256']
    failed=read(Path(read(P/'preparation_receipt_01.json')['result']['deployment']['path']))
    actual=read(D)
    assert actual['request']['class_gain_spec_by_role']==failed['request']['class_gain_spec_by_role']
    assert actual['request']['parameters_by_role']==failed['request']['parameters_by_role']
    assert actual['request']['input_identity']==failed['request']['input_identity']
'''
    source=source.replace(marker,guard)
    source=source.replace('registered_new_strength_intervention=pin(authpath),',
        "registered_identification_point=pin(authpath),verified_technical_repair=pin(P/'portable_gain_cause_review_01.json'),actual_Kaggle_validation=pin(records[0]['local_path']),")
    source=source.replace('One new registered Cow/Dog identification point. Never resubmit an intent.',
        'One cause-verified corrective Cow/Dog execution; scientific input values unchanged.')
    path=P/'submit_registered_cowdog24p_once_01.py'
    compile(source,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    print(json.dumps(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),submissions=0)))

if __name__=='__main__':main()
