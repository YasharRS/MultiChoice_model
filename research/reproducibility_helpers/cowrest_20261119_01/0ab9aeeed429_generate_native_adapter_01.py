"""Create a new explicitly supervised W0 adapter; preserve the old blueprint."""
from pathlib import Path
import hashlib,json
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P=Path(__file__).resolve().parent
OLD=B/'work/W0_CupPear_native_preparation_01'
def pin(p):
    raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def change(source,old,new):
    assert source.count(old)==1,(old[:90],source.count(old));return source.replace(old,new)
def main():
    original=OLD/'shared_W0_CupPear_wang_native.py';entry=OLD/'shared_W0_CupPear_wang_hosted_entry.py'
    assert pin(original)['sha256']=='a53bea3d9e9788a62acd696421429ad7530c47ab313fbdf439c7fa2cb0a2c365'
    assert pin(entry)['sha256']=='b69530adf1ae6a391b198fa9a34a6637813852e027c5247f9cfffa031c80934a'
    source=original.read_text(encoding='utf8').replace('CupPear','CowRest')
    source=source.replace('full_cohort_shared_CowRest_residual','full_cohort_actual_native_R3_Cow_vs_rest_residual')
    source=change(source,'    expected_geometry = dict(schema="sized_wang_native_geometry_v1", task="4class", total_neurons=4000, center=params)',
        '    expected_geometry = dict(schema="sized_wang_native_geometry_v1", task="4class", total_neurons=4000, center=SynapticCircuit().to_dict())')
    source=change(source,'ASSET_FILE = "candidate_evidence.npy"','ASSET_FILE = "candidate_evidence.npy"\nHEAD_FILE = "candidate_head.npy"')
    source=change(source,'    candidate.setflags(write=False)',
        '    head_bytes=(code/HEAD_FILE).read_bytes()\n'
        '    require(_sha(head_bytes)==identity["candidate_head"], "Candidate weight file changed")\n'
        '    head=np.load(BytesIO(head_bytes),allow_pickle=False)\n'
        '    require(head.dtype==np.float64 and head.shape==(256,4) and np.isfinite(head).all()\n'
        '        and _sha(head.tobytes(order="C"))==identity["candidate_head_canonical_float64_C_order_sha256"], "Exact shared W0 candidate weights required")\n'
        '    candidate.setflags(write=False)')
    source=change(source,'    return dict(head_role=role, head_intervention_sha256=None if anchor else digest(request),',
        '    return dict(effective_DATA_head_file_sha256=(identity["candidate_head"] if role=="candidate" else identity["base_head"]) if mode=="data" else None,\n'
        '        effective_DATA_evidence_file_sha256=(identity["candidate_evidence"] if role=="candidate" else identity["original_technical_evidence"]) if mode=="data" else None,\n'
        '        human_supervised_connection_correction=bool(mode=="data" and role=="candidate"),\n'
        '        head_role=role, head_intervention_sha256=None if anchor else digest(request),')
    source=change(source,'    require(parameters == request["input_identity"]["intrinsic_parameters"]',
        '    expected_parameters=request["input_identity"]["geometry"]["center"] if mode=="anchor" else request["input_identity"]["intrinsic_parameters"]\n'
        '    require(parameters == expected_parameters')
    for name,text in [('shared_W0_CowRest_wang_native.py',source),('shared_W0_CowRest_wang_hosted_entry.py',entry.read_text(encoding='utf8').replace('CupPear','CowRest'))]:
        compile(text,name,'exec');p=R/'tools'/name
        with p.open('x',encoding='utf8',newline='\n') as f:f.write(text)
    record=dict(schema='W0_CowRest_new_adapter_from_retained_blueprint_v1',original_sources=[pin(original),pin(entry)],
        new_sources=[pin(R/'tools/shared_W0_CowRest_wang_native.py'),pin(R/'tools/shared_W0_CowRest_wang_hosted_entry.py')],
        old_blueprint_not_modified=True,all_new_human_supervision_declared=True,
        demonstrated_geometry_versus_DATA_parameter_distinction='Actual stored N4000 geometry.center is original default; DATA theta0 is NMDAg.8705756446119527/tau115. Original anchors use geometry.center. New guards bind these separately, not the unexecuted old blueprint assumptions.',
        no_change_to_neural_equations_or_solver=True,new_native_runs=0,accepted=False)
    with (P/'native_adapter_generation_01.json').open('x',encoding='utf8',newline='\n') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps(record))
if __name__=='__main__':main()
