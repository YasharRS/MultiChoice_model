"""One fresh connection after a verified read-only GetDataset connection reset."""
import hashlib,json
from pathlib import Path

P=Path(__file__).resolve().parent
B=P.parents[1]

def main():
    root=B/'output/filtered_wang_fit_20261118_01'
    previous=json.loads((root/'K3_cowdog24p_dispatch_01/runtime.json').read_bytes())
    assert previous['status']=='read_only_admission_failure_no_submission' and previous['intent_exists'] is False
    assert previous['error']['type']=='ConnectionError' and previous['submissions']==0
    path=Path(previous['deployment']['path'])
    doc=json.loads(path.read_bytes())
    assert doc['status']=='prepared_local' and 'submission' not in doc
    assert not (path.parent/'submission_intents'/(doc['job']['job']+'.json')).exists()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==previous['current_deployment']['sha256']==previous['deployment']['sha256']
    source=(P/'submit_registered_cowdog24p_once_01.py').read_text(encoding='utf8')
    for old,new in [('K3_cowdog24p_dispatch_01','K3_cowdog24p_dispatch_02'),
                    ('fresh_cowdog24p_admission_01.json','fresh_cowdog24p_admission_02.json'),
                    ('prepared_deployment_before_submission_01.json','prepared_deployment_before_submission_02.json')]:
        assert source.count(old)==1,old
        source=source.replace(old,new)
    scope=dict(__name__='_readonly_reset_recovery_once',__file__=__file__)
    exec(compile(source,__file__+':same_submission_new_readonly_connection','exec'),scope)
    scope['main']()

if __name__=='__main__':main()
