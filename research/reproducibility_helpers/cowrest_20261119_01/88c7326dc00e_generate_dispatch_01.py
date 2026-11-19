"""Adapt the once-only isolated dispatcher to the new fully reviewed W0 model."""
from pathlib import Path
import ast,hashlib,json
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project');P=Path(__file__).resolve().parent
def one(s,a,b):assert s.count(a)==1,(a[:85],s.count(a));return s.replace(a,b)
def main():
    old=B/'work/K3_CowHorse_feature_01/submit_native_pair_once_01.py';s=old.read_text(encoding='utf8')
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='ec9622a4b6bfb852d1938dfac12804407dce46375d440d293508baa06202a2cb'
    s=s.replace('K3_CowHorse_feature','W0_CowRest').replace('K3_CowHorse_pair','W0_CowRest_pair')
    line=next(x for x in s.splitlines() if x.startswith('D=B/'))
    s=one(s,line,"D=B/'work/W0_CowRest_feature_R1_02/yasharkhiabanian/w0-cowrest-533dfceaa9c9/deployment.json'")
    s=one(s,"'dd5db694fe5793079751e83b5c5decdc2fbfdfd2c9d09079c5e907bccd48aed0'","'9296085cb93239084abe466bd9bbcd665793959d4528523eb7eb4ce7dbbbb85f'")
    s=one(s,"doc['request']['correction_proposal_sha256']==pin(P/'native_study_01.json')['sha256']","doc['request']['registration_sha256']==pin(P/'native_study_02.json')['sha256']")
    s=one(s,"            assert doc['request']['global_sensory_gain_by_role']==dict(reference=1.,candidate=1.)\n",'')
    first=s.index("            proofpath=P/'uploaded_physics_parameter_guard_equivalence_01.json'")
    end=s.index("            for receipt in read(P/'native_source_bindings_03.json')['sources']:",first)
    s=s[:first]+"            assert packet['all720_role_input_values_and_actual_loader_verified'] and packet['full_bootstrap_and_complete_source_model_allowlist_verified']\n            assert packet['original_neural_equations_protocol_dt_and_DT_offset_unchanged'] and packet['negative_tests_passed']==9\n"+s[end:]
    s=s.replace('native_source_bindings_03.json','native_source_bindings_01.json')
    s=s.replace('two_explicitly_different_human_supervised_heads=True','visual_reference_and_one_explicit_human_supervised_shared_head=True')
    ast.parse(s)
    p=P/'submit_native_pair_once_01.py'
    with p.open('x',encoding='utf8',newline='\n') as f:f.write(s)
    print(json.dumps(dict(source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),submissions=0)))
if __name__=='__main__':main()
