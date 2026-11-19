"""Create a new explicit two-head contract; old submitted sources stay unchanged."""
import ast,hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
T=R/'tools'
def pin(path):
    path=Path(path).resolve();data=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
def write(path,text):
    compile(text,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as stream:stream.write(text)
def replace_function(source,name,new):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+new+'\n'+''.join(lines[node.end_lineno:])
def main():
    pair=json.loads((O/'K3_CowHorse_pair_input_export_01/export_manifest.json').read_bytes())
    correction=dict(schema='human_supervised_CowHorse_shared_weight_correction_v1',
        pair_identity_sha256=pair['input_pair_identity_sha256'],roles=pair['identity']['roles'],
        independent_fit_review_sha256=pair['independent_fit_review']['sha256'],
        supervision='same_cohort_human_minus_native_shared_weight_residual_no_per_image_parameters')
    old=T/'shared_half_globalgain_native.py';source=old.read_text(encoding='utf8')
    source=source.replace('fixed_half_K3_globalgain_','shared_K3_cowhorse_pair_').replace('shared_half_globalgain_native','shared_K3_cowhorse_pair_native')
    source=source.replace('exploratory_fixed_half_head_global_sensory_gain_tau24_R1','exploratory_two_human_supervised_heads_CowHorse_tau24_R1')
    source=source.replace("PROPOSAL_SHA256='27c24de6a00197175dbe1d212c25d242251dfa9ed07f88a1a457eca1cef57f90'",'PROPOSAL_SHA256='+repr(pin(P/'native_study_01.json')['sha256']))
    source=source.replace("'global_sensory_gain_by_role'}","'global_sensory_gain_by_role','correction_input_identity'}")
    source=source.replace('candidate=0.5','candidate=1.0').replace('gains1.0/.5','gains1.0/1.0')
    source=source.replace('single registered lower-dose global-gain point','registered feature-dependent shared correction')
    source=source.replace('fixed_half_globalgain_','CowHorse_pair_').replace('fixed_head_globalgain_','CowHorse_pair_')
    source=source.replace('DATA_only_before_unchanged_relative_class_scaling','DATA_gain_fixed1_before_unchanged_relative_class_scaling')
    source=source.replace('import hashlib,inspect','import hashlib,inspect\nfrom pathlib import Path\nfrom io import BytesIO\nfrom types import SimpleNamespace')
    marker='\n\ndef _parent_pin():'
    assert source.count(marker)==1
    source=source.replace(marker,'\nCORRECTION_IDENTITY='+repr(correction)+"\nCORRECTION_ASSET_FILE='cowhorse_candidate_evidence.npy'\nCORRECTION_HEAD_FILE='cowhorse_candidate_head.npy'\n\ndef correction_identity():return CORRECTION_IDENTITY\n"+marker)
    source=source.replace('    parent.validate_request(parent_contract(request))','    parent.validate_request(parent_contract(request))\n    require(request["correction_input_identity"]==correction_identity(),"Exact two-head correction identity required")')
    source=replace_function(source,'load_inputs','''def load_inputs(code,capsule,job,geometry,protocol,plan):
    _parent_pin();source=inspect.getsource(parent.load_inputs);scope=dict(vars(parent),validate_request=validate_request)
    exec(compile(source,__file__+':pinned_canonical_base_load','exec'),scope)
    base=scope['load_inputs'](code,capsule,job,geometry,protocol,plan)
    identities=base.request['correction_input_identity']['roles']
    ref=identities['reference'];candidate=identities['candidate']
    require(ref['head_file_sha256']==HALF_HEAD_SHA256 and ref['evidence_file_sha256']==HALF_EVIDENCE_SHA256,
        'Canonical half-head must remain the actual reference')
    raw=(Path(code)/CORRECTION_ASSET_FILE).read_bytes();headraw=(Path(code)/CORRECTION_HEAD_FILE).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==candidate['evidence_file_sha256']
        and hashlib.sha256(headraw).hexdigest()==candidate['head_file_sha256'],'Corrected model payload changed')
    value=np.load(BytesIO(raw),allow_pickle=False);head=np.load(BytesIO(headraw),allow_pickle=False)
    require(value.dtype==head.dtype==np.float64 and value.shape==(540,30,3) and head.shape==(256,3)
        and np.isfinite(value).all() and np.isfinite(head).all() and np.all(value>=0.),'Corrected model domain differs')
    require(hashlib.sha256(value.tobytes(order='C')).hexdigest()==candidate['evidence_canonical_sha256']
        and hashlib.sha256(head.tobytes(order='C')).hexdigest()==candidate['head_canonical_sha256'],
        'Corrected model canonical arrays changed')
    require(not np.array_equal(value,base.candidate),'No new candidate evidence')
    value.setflags(write=False)
    return SimpleNamespace(request=base.request,candidate=base.candidate,correction=value)
''')
    source=replace_function(source,'route_evidence','''def route_evidence(mode,original,index,role,inputs):
    row=parent.route_evidence(mode,original,index,role,inputs)
    if mode!='data':return row
    validate_request(inputs.request)
    return inputs.candidate[index] if role=='reference' else inputs.correction[index]
''')
    source=replace_function(source,'scaled_input_evidence','''def effective_data_evidence(inputs,request,role):
    validate_request(request);validate_role(role)
    name='candidate_evidence' if role=='reference' else 'correction_evidence'
    value=inputs[name]
    require(value.dtype==np.float64 and value.shape==(540,30,3) and np.isfinite(value).all()
        and np.all(value>=0.),'Exact full pre-class-scaling model evidence required')
    expected=request['correction_input_identity']['roles'][role]['evidence_canonical_sha256']
    require(hashlib.sha256(value.tobytes(order='C')).hexdigest()==expected,'Wrong role evidence payload')
    return value
''')
    proof=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='proof_metadata')
    body=ast.get_source_segment(source,proof)
    body=body.replace('    return value',"""    actual=request['correction_input_identity']['roles'][role]
    value.update(model_pair_input_identity_sha256=request['correction_input_identity']['pair_identity_sha256'],
        effective_DATA_head_file_sha256=actual['head_file_sha256'] if mode=='data' else None,
        effective_DATA_evidence_file_sha256=actual['evidence_file_sha256'] if mode=='data' else None,
        human_supervised_connection_correction=mode=='data' and role=='candidate')
    if mode=='data':
        value['head_candidate_evidence_file_sha256']=actual['evidence_file_sha256']
        value['head_candidate_evidence_array_sha256']=actual['evidence_canonical_sha256']
    return value""")
    source=replace_function(source,'proof_metadata',body+'\n')
    doc='''"""Two explicitly distinct human-supervised input heads at fixed tauE24/gain1.

input_identity is the authenticated canonical half-head base. The complete
request/physical identities additionally bind each actual head and evidence.
Only candidate DATA uses the new shared weights; anchors/controls stay original.
"""'''
    first=ast.parse(source).body[0];lines=source.splitlines(keepends=True);source=doc+'\n'+''.join(lines[first.end_lineno:])
    write(T/'shared_K3_cowhorse_pair_native.py',source)
    fixture='''"""Same six checked tau24 cases; head weights do not alter the equations."""
from pathlib import Path
import hashlib
from tools import shared_half_globalgain_fixture as base
assert hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()==EXPECTED
FIXTURE_SHA256=base.FIXTURE_SHA256
CASES=base.CASES
overlay=base.overlay
target_parameters=base.target_parameters
verify_additional_cases=base.verify_additional_cases
verifier=base.verifier
'''.replace('EXPECTED',repr(pin(T/'shared_half_globalgain_fixture.py')['sha256']))
    write(T/'shared_K3_cowhorse_pair_fixture.py',fixture)
    hosted=(T/'shared_half_globalgain_hosted_entry.py').read_text(encoding='utf8')
    hosted=hosted.replace('shared_half_globalgain_native','shared_K3_cowhorse_pair_native').replace('fixed_half_K3_globalgain_','shared_K3_cowhorse_pair_')
    hosted=hosted.replace('Measure one explicit global DATA-gain intervention on the unchanged tau24 half-head.',
        'Measure the two explicitly different shared heads at identical tau24 and DATA gain1.')
    write(T/'shared_K3_cowhorse_pair_hosted_entry.py',hosted)
    result=dict(schema='new_two_head_CowHorse_native_source_generation_v1',base_sources=[pin(old),pin(T/'shared_half_globalgain_fixture.py'),pin(T/'shared_half_globalgain_hosted_entry.py')],
        new_sources=[pin(T/name) for name in ['shared_K3_cowhorse_pair_native.py','shared_K3_cowhorse_pair_fixture.py','shared_K3_cowhorse_pair_hosted_entry.py']],
        correction_identity=correction,submitted_sources_unchanged=True,native_submissions=0,accepted=False)
    with (P/'native_source_generation_01.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
if __name__=='__main__':main()
