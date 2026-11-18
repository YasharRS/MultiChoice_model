"""Run the new receipt-path collector once using already preserved native files."""
import argparse,ast,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    spec=importlib.util.spec_from_file_location('_immutable_attestation_path_recovery',reg['collector_recovery']['path'])
    repair=importlib.util.module_from_spec(spec);spec.loader.exec_module(repair)
    half=repair.original.support(reg['half_support']['path'])
    _,before,_=repair.original.collector(half);_,after,_=repair.collector(half)
    assert set(before)==set(after) and all(before[k]==after[k] for k in before if k!='intake')
    class ReplaceReceipt(ast.NodeTransformer):
        count=0
        def visit_Constant(self,node):
            if node.value=='official_start_attestation.json':self.count+=1;return ast.copy_location(ast.Constant('official_runtime_attestation_02.json'),node)
            return node
    transformer=ReplaceReceipt();expected=transformer.visit(ast.parse(before['intake']))
    assert transformer.count==1 and ast.dump(expected)==ast.dump(ast.parse(after['intake']))
    cpu,wall=time.process_time(),time.monotonic();out=Path(reg['output'])
    assert not out.exists()
    value=repair.collect(Path(reg['approved_repo']),Path(reg['deployment']['path']),Path(reg['inventory']['path']),out/'native_review_01',Path(reg['half_support']['path']))
    report=dict(schema='exact_fixed_half_timing_receipt_recovery_completion_v2',status='native_R1_bank_verified_pending_independent_review',
        registration=pin(regpath),source=pin(__file__),deployment=reg['deployment'],native_bank=value['verified_bank'],scope_review=value['scope_review'],
        failed_attempt_preserved=reg['prior_failed_runtime'],official_metadata_addendum=reg['new_official_attestation'],
        generated_source_AST_diff_only_attestation_filename=True,original_numerical_sources_unchanged=True,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,completed_at=datetime.now(timezone.utc).isoformat(),
        no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(completion=pin(out/'report.json'),native_bank=value['verified_bank'],CPU_seconds=report['process_CPU_seconds'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
