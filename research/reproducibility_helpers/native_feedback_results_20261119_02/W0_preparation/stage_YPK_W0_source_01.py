"""Reuse the unchanged private legacy W0 capsule on a runtime-verified owner."""
from copy import deepcopy
import hashlib,json
from pathlib import Path
from tools.stage_continuous_wang_inputs import stage_one
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
P=Path(__file__).resolve().parent
old=json.loads((B/'output/filtered_wang_fit_20261118_01/preferred_private_inputs_01/4class.json').read_bytes())
assert old['status']=='verified_private_v1'
plan=deepcopy(old['plan'])
assert plan['task']=='4class' and plan['private'] is True and plan['expected_version']==1
assert plan['file']['sha256']=='4cb272f465253c6ecc6d3bb7f6c6d269cb7aa165aa72f16ab895daff664892f3'
assert hashlib.sha256(Path(plan['source']['path']).read_bytes()).hexdigest()==plan['file']['sha256']
owner='yasharkhiabanian'
plan.update(account=owner,profile=owner,credential_store='os_keychain',dataset=owner+'/'+plan['dataset'].split('/')[1])
record=stage_one(plan,P/'YPK_W0_private_input_01.json')
print(json.dumps(dict(status=record['status'],dataset=plan['dataset'],private=True,unchanged_original_capsule=True,
    legacy_aggregate_files_skipped_by_bootstrap=True,new_filtered_targets_uploaded=False,notebook_submissions=0)))
raise SystemExit(0 if record['status']=='verified_private_v1' else 2)
