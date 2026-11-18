from pathlib import Path
import json,sys
APPROVED=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_approved_c119e37')
OUT=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project\output\filtered_wang_fit_20261118_01')
sys.path.insert(0,str(APPROVED))
from tools import stage_continuous_wang_inputs as stage
source=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\work\continuous_wang_20261116_v50\independent_Kaggle_notebooks_02\t11_wang_fit_v50_input.bin')
owner='yasharkhiabanian'
identity=stage.bind(source)
assert identity['sha256']=='ea1d9ea97b32b33866ea390dacff4f4c0f91a06eaf71982e968cae21e5836b7d' and source.stat().st_size==9443221
registration=json.loads((OUT/'new_compute_account_registration_01.json').read_text(encoding='utf-8-sig'))
assert registration['verified'] and registration['account']==owner and registration['credential_store']=='os_keychain'
plan=dict(task='3class',account=owner,profile=owner,credential_store='os_keychain',
    dataset=owner+'/t11-wang-v50-ea1d9ea97b32',source=identity,
    file=dict(remote_name=source.name,bytes=source.stat().st_size,sha256=identity['sha256']),private=True,expected_version=1)
planpath=OUT/'new_compute_K3_private_input_plan_01.json'
assert not planpath.exists()
with planpath.open('x',encoding='utf8') as f:json.dump(plan,f,indent=2)
result=stage.stage_one(plan,OUT/'new_compute_K3_private_input_01.json')
print(json.dumps(dict(status=result['status'],account=owner,dataset=plan['dataset'],notebook_submissions=0,receipt=str(OUT/'new_compute_K3_private_input_01.json'),raw_human_uploaded=False)))
raise SystemExit(0 if result['status']=='verified_private_v1' else 2)
