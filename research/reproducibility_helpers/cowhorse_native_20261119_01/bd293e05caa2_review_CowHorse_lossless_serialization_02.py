"""Exercise both real notebook serializers and recover every model/source byte."""
import argparse,ast,base64,hashlib,json,os,sys,time,zlib,lzma
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def literals(path):
    book=read(path);source='\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code')
    values={}
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            try:values[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    return source,values
def main(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        from tools import adaptive_filtered_wang_gpu as adaptive,CowHorse_lossless_notebook as codec
        deploy,_=adaptive.modules(Path(reg['approved_repo']))
        _,old=literals(reg['partial_notebook']['path']);models={}
        for name,value in old['OVERLAY'].items():
            raw=zlib.decompress(base64.b64decode(value,validate=True))
            assert hashlib.sha256(raw).hexdigest()==old['OVERLAY_SHA256'][name];models[name]=raw
        manifest=read(reg['pair_manifest']['path']);payload=dict(path=reg['capsule_filename'],sha256=old['PAYLOAD_SHA256'])
        geometry=manifest['identity']['geometry'];out=Path(reg['output']);out.mkdir(exist_ok=False)
        ordinary,ordinarybook=deploy.notebook(out/'ordinary_notebook.ipynb',payload,models,'3class',geometry)
        lossless,_=codec.notebook_function(deploy)
        compact,compactbook=lossless(out/'compact_notebook.ipynb',payload,models,'3class',geometry)
        assert compact==ordinary==old['PACKAGE_SHA256']
        source,new=literals(out/'compact_notebook.ipynb')
        assert new['OVERLAY_SHA256']==old['OVERLAY_SHA256'] and new['PACKAGE_SHA256']==old['PACKAGE_SHA256']
        assert 'decompress(b85decode(payload))' in source and 'from lzma import decompress' in source
        assert len(source.encode())<1000000
        for name,value in new['OVERLAY'].items():
            actual=lzma.decompress(base64.b85decode(value))
            assert actual==models[name] and hashlib.sha256(actual).hexdigest()==old['OVERLAY_SHA256'][name]
        from tools.prepare_shared_K3_half_R3 import support
        from tools.shared_K3_cowhorse_pair_support import paired_support
        half=support(Path(reg['half_support']['path']));paired=paired_support(half,reg['pair_manifest']['path'])
        half_package,half_book=paired.half_notebook(deploy,out/'actual_half_pipeline_notebook.ipynb',payload,models,'3class',geometry)
        half_source,half_values=literals(out/'actual_half_pipeline_notebook.ipynb')
        expected_package,original_source=codec.notebook_source(deploy,payload,models,'3class',geometry)
        assert half_package==expected_package==ordinary and half_source==half.safe_display(original_source)
        assert len(half_source.encode())<1000000 and half_values['OVERLAY_SHA256']==old['OVERLAY_SHA256']
        for name,value in half_values['OVERLAY'].items():assert codec.decode_overlay(value)==models[name]
        report=dict(schema='independent_two_head_lossless_notebook_codec_review_v1',status='passed',registration=pin(registration),
            source=pin(__file__),partial_notebook=reg['partial_notebook'],original_code_size_limit_failure_preserved=True,
            ordinary_notebook=ordinarybook,compact_notebook=compactbook,compact_code_bytes=len(source.encode()),
            actual_half_pipeline_and_optional_display_guard_verified=True,every_overlay_model_and_source_byte_exact=True,overlay_files=len(models),package_identity_unchanged=True,
            original_capsule_unchanged=True,encoding=codec.ENCODING,process_CPU_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-wall,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),compact_code_bytes=report['compact_code_bytes'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
