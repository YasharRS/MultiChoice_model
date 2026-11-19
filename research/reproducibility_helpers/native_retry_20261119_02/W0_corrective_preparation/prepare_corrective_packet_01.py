"""Prepare the same W0 scientific pair in a new, fully checked executor packet."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return pin(p)


def run(regpath):
    reg=json.loads(regpath.read_bytes());assert pin(__file__)['sha256']==reg['source']['sha256']
    from tools import w0_sensory_variance_fixed_gpu as packet
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    study=json.loads((P/'study_registration_01.json').read_bytes())
    for receipt in study['source_pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        result=packet.prepare(R.parent/'Multichoice_goal38_approved_c119e37',Path(study['prepared']['path']),
            Path(study['request']['path']),P/'study_registration_01.json',B/'work/W0_sensory_variance_fix_R1_01',
            'yasharkhiabanian',parent_banks=(),active_deployments=[
                B/'work/K3_global_gain_R1_01/yasharkhiabanian/t11-globalgain-0ae1e35a2d17/deployment.json'])
    old=json.loads((B/'work/W0_sensory_variance_R1_02/yasharkhiabanian/w0-sensory-var-c9696d31eb2b/deployment.json').read_bytes())
    new=json.loads(Path(result['deployment']['path']).read_bytes())
    assert new['request']==old['request'] and new['job']['kernel_slug']!=old['job']['kernel_slug']
    assert result['execution_binding']['fresh_data_batches']==72 and not result['cache_parent_ancestry']
    receipt=put(P/'preparation_receipt_01.json',dict(schema='exact_W0_variance_corrective_packet_preparation_v1',
        result=result,unchanged_scientific_request=True,process_CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,submissions=0,accepted=False))
    out=Path(reg['output']);out.mkdir()
    report=put(out/'report.json',dict(schema='registered_W0_variance_executor_repair_preparation_v1',
        status='passed_local_preparation_pending_complete_independent_packet_review',source=pin(__file__),
        registration=pin(regpath),receipt=receipt,deployment=result['deployment'],
        no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall))
    print(json.dumps(dict(report=report,deployment=result['deployment'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)
