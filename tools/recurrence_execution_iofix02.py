"""Additional immutable transport proof; reuse private upload and v1 audits."""
from pathlib import Path
import argparse,json
from tools.recurrence_execution import preflight as original_preflight,upload,verify
from tools.seal_nmda_charge_image_review import read,meta
from tools.recurrence_argument_repair_sources import gate,worker
from tools.kaggle_parallel_vision import write_json

ROOT=Path(__file__).resolve().parents[1]


def preflight(jobs,output):
    reg=read(ROOT/'research/TRUE_RECURRENCE_ARGUMENT_REPAIR_20261103_v29_02.json')
    spec=reg['transport_frontend_review'];proof=read(spec['path'])
    if meta(spec['path'])!=spec or proof['status']!='verified_frontend_only' or not proof['passed']:
        raise ValueError('Demonstrated case-sensitive bug and byte-exact repair required')
    for name,h in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=h:raise ValueError('Registered corrective code changed')
    for name,h in reg['original_physics_source_sha256'].items():
        if meta(ROOT/name)['sha256']!=h:raise ValueError('Neural equation or original parameter code changed')
    if (ROOT/'decision/recurrence_ablation_validation_iofix.py').read_bytes()!=gate(ROOT):raise ValueError('Neural CUDA gate changed beyond I/O')
    if (ROOT/'behavioral/research/recurrence_nominal_iofix.py').read_bytes()!=worker(ROOT):raise ValueError('Corrective worker changed')
    result=original_preflight(jobs,output)
    result.update(transport_frontend_review=spec,original_neuron_physics_unchanged=True,
        independent_actual_parameter_payload_review_required=True,
        corrected_worker_module='behavioral.research.recurrence_nominal_iofix')
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=('preflight','upload','verify'),required=True)
    for n in ('jobs','state','proof','output'):p.add_argument('--'+n,type=Path)
    a=p.parse_args()
    if a.action=='preflight':r=preflight(a.jobs,a.output)
    elif a.action=='upload':r=upload(a.jobs,a.state,a.proof)
    else:r=verify(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'])))
