"""Repair only the local receipt shape before any upload or native execution."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import w0_sensory_variance_gpu as packet,w0_sensory_variance_contract as native


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def save(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')
    return pin(p)


def main():
    cpu,wall=time.process_time(),time.monotonic()
    oldpath=P/'native_study_registration_01.json';study=json.loads(oldpath.read_bytes())
    for key in ('prepared','request'):
        before=study[key];study[key]=packet.pin(before['path'])
        assert {k:v for k,v in before.items() if k!='bytes'}==study[key]
    assert not (B/'work/W0_sensory_variance_R1_01').exists(), 'Reconcile any prepared or ambiguous earlier work first'
    save(P/'native_preparation_receipt_shape_failure_01.json',dict(
        cause='The frozen builder compares two-field path/SHA receipts exactly. Additional bytes metadata in prepared/request receipts caused local intake rejection before package construction.',
        previous_study=pin(oldpath),previous_source=pin(P/'prepare_native_pair_01.py'),
        parameter_or_request_content_change=False,previous_GPU_submissions=0,previous_native_DATA_paths=0,
        failed_preparation_process_CPU_seconds_unknown=True,accepted=False))
    study.update(prior_preparation_registration=pin(oldpath),local_receipt_shape_repair_only=True,
        registered_at=datetime.now(timezone.utc).isoformat())
    registration=save(P/'native_study_registration_02.json',study)
    request=json.loads(Path(study['request']['path']).read_bytes())['native_request']
    native.validate_trials(request,native.parameter_pair()[0],native.zero_gain_spec(4),native.RETAINED_REFERENCE)
    result=packet.prepare(R.parent/'Multichoice_goal38_approved_c119e37',Path(study['prepared']['path']),
        Path(study['request']['path']),Path(registration['path']),B/'work/W0_sensory_variance_R1_02',
        'yasharkhiabanian',parent_banks=(),active_deployments=[])
    assert result['execution_binding']['fresh_data_batches']==72 and result['cache_parent_ancestry']==[]
    receipt=save(P/'native_preparation_receipt_02.json',dict(schema='W0_variance_local_preparation_receipt_v2',
        registration=registration,result=result,process_CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,submissions=0,accepted=False))
    print(json.dumps(dict(receipt=receipt,deployment=result['deployment'],submissions=0)))


if __name__=='__main__':main()
