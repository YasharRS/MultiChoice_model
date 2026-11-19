"""Translate the explicit one-head native packet constructor to the W0 contract."""
from pathlib import Path
import hashlib,json
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart');P=Path(__file__).resolve().parent
def pin(p):
    raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def one(s,a,b):assert s.count(a)==1,(a[:80],s.count(a));return s.replace(a,b)
def main():
    p=R/'tools/prepare_shared_rank_one_wang.py';source=p.read_text(encoding='utf8')
    assert pin(p)['sha256']=='267183d9903ce1e7d8b17eb6671c18f367b6a75b894817e364ce3d4f9bccd9fb'
    for a,b in [('shared_rank_one_wang_native','shared_W0_CowRest_wang_native'),('shared_rank_one_wang_hosted_entry','shared_W0_CowRest_wang_hosted_entry'),('shared_K3_connector','shared_W0_CowRest_connector'),('bounded_shared_rank_one_K3_R1','bounded_shared_rank_one_W0_CowRest_R1'),('"3class"','"4class"'),('K3 connector','W0 CowRest connector'),('t11-wang-v50-','w0-wang-v50-'),('t11-rank-one-','w0-cowrest-')]:source=source.replace(a,b)
    source=one(source,'OUTPUT_FORECAST = 55_050_240','OUTPUT_FORECAST = 78_643_200')
    source=one(source,'from tools import shared_W0_CowRest_wang_native as worker',
        'from tools import shared_W0_CowRest_wang_native as worker\nfrom tools import shared_W0_CowRest_input as input_contract\nfrom tools import w0_sensory_variance_fixture as fixture\nfrom tools.W0_CowRest_bootstrap import notebook')
    source=one(source,'    export = adaptive.read(args.input_manifest)','    export = input_contract.load_export(args.input_manifest)["manifest"]')
    source=one(source,'and export["working_class_scaling_already_applied"] is False\n         and export["original_technical_tensor_byte_exact"] is True,',
        'and export["original_technical_tensor_byte_exact"] is True,')
    source=one(source,'== 27','== 36')
    source=one(source,'                     "candidate_evidence.npy": candidate})',
        '                     "candidate_evidence.npy": candidate,\n                     "candidate_head.npy":exact_bytes(export["payloads"]["candidate_shared_head"])})\n'
        '    overlays["decision/sized_kinetic_validation.py"]=fixture.overlay(overlays["decision/sized_kinetic_validation.py"].decode()).encode()\n'
        '    for name in ("w0_sensory_variance_fixture.py","fixed_half_head_timing_fixture.py"):\n'
        '        overlays["tools/"+name]=(local/name).read_bytes()')
    source=source.replace('total_data_batches=54','total_data_batches=72').replace('fresh_data_batches=54','fresh_data_batches=72')
    source=one(source,'    package, book = deploy.notebook(run_dir / "fit.ipynb", capsule, overlays, "4class", lock["geometry"])',
        '    package, book = notebook(deploy,run_dir / "fit.ipynb", capsule, overlays, "4class", lock["geometry"])')
    compile(source,'prepare_shared_W0_CowRest_wang.py','exec')
    out=R/'tools/prepare_shared_W0_CowRest_wang.py'
    with out.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    with (P/'native_builder_generation_01.json').open('x',encoding='utf8',newline='\n') as f:json.dump(dict(original=pin(p),new_builder=pin(out),model='Explicit W0 720-image/4000-neuron new shared CowRest head, unchanged reference; one actual R1 per role',accepted=False),f,indent=2);f.write('\n')
    print(json.dumps(dict(builder=pin(out),new_native_runs=0)))
if __name__=='__main__':main()
