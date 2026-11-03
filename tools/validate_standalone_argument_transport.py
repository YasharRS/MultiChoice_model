"""Reproduce case-sensitive CUDA filename failure and check exact-byte repair."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,gc,json,sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from brian2.core.variables import VariableView
from brian2.input.timedarray import TimedArray
from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.recurrence_ablation import RecurrenceCircuit,build_recurrence_network
from decision.standalone_arguments import prepare_case_safe_arguments
from tools.seal_nmda_charge_image_review import read,meta
from tools.kaggle_parallel_vision import write_json


def run(registration):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=digest:raise ValueError('Registered transport test changed')
    spec=reg['CPU_reference'];reference=read(spec['path'])
    if meta(spec['path'])!=spec:raise ValueError('Original CPU model proof changed')
    for name,digest in reference['source_hashes'].items():
        if meta(ROOT/name)['sha256']!=digest:raise ValueError('Completed neuron model changed')
    root=Path(reg['output'])
    if root.exists():raise FileExistsError('Preserve every transport regression attempt')
    root.mkdir(parents=True)
    report=dict(schema='case_sensitive_standalone_transport_regression_v29',status='running',passed=True,
        registration=meta(registration),neuron_equations_or_parameters_changed=False,
        simulated_GPU_or_behavioral_result=False,cases={})
    for k in (3,4):
        cfg=WangConfig(k,batch_size=2,duration_ms=10,stim_on_ms=1,stim_off_ms=9)
        rates=RateSchedule(np.zeros((100,2,k)))
        model=build_recurrence_network(cfg,stimulus_rates_hz=rates)
        folder=root/('K'+str(k));folder.mkdir();device=CPPStandaloneDevice();device.project_dir=str(folder/'safe_project')
        checked=[]
        for name,parameters in reference['parameter_cases'].items():
            params=[RecurrenceCircuit.from_dict(v) for v in parameters]
            arguments=model.run_args(rates,params)
            old=[];old_names=set()
            oldfolder=folder/'old_files'/name;oldfolder.mkdir(parents=True)
            for key,value in arguments.items():
                prepare=device._prepare_variableview_run_arg if isinstance(key,VariableView) else device._prepare_timed_array_run_arg
                var,value_string,filename,array=prepare(key,value)
                if filename:
                    payload=array.tobytes(order='C');(oldfolder/filename).write_bytes(payload);old_names.add(filename)
                    old.append(dict(variable=var,filename=filename,lowered=filename.lower(),
                        expected_bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
            # Exact filename comparison emulates Linux instead of inheriting
            # Windows' case-insensitive Path.exists behavior.
            failures=[v for v in old if v['lowered'] not in old_names]
            if len(failures)!=4 or any('fit_recurrent_' not in v['variable'] for v in failures):
                raise ValueError('The demonstrated four-array failure was not reproduced')
            command,receipt=prepare_case_safe_arguments(device,arguments,folder/(name+'_receipt.json'))
            if len(command)!=len(arguments):raise ValueError('An argument was dropped')
            byvar={v['variable']:v for v in old};new_names={p.name for p in (Path(device.project_dir)/'static_arrays').iterdir()}
            for item,arg in zip(receipt['arrays'],command):
                variable,value=arg.split('=',1)
                if variable!=item['variable']:raise ValueError('Original variable name changed')
                if 'filename' in item:
                    if item['filename']!=item['filename'].lower() or item['filename'] not in new_names:raise ValueError('Unsafe filename')
                    payload=(Path(device.project_dir)/value).read_bytes()
                    if hashlib.sha256(payload).hexdigest()!=byvar[variable]['sha256']:raise ValueError('Official parameter bytes changed')
                    if payload!=(oldfolder/byvar[variable]['filename']).read_bytes():raise ValueError('Parameter serialization changed')
            checked.append(dict(case=name,original_case_sensitive_missing_arrays=failures,
                exact_byte_repair_passed=True,receipt=meta(folder/(name+'_receipt.json'))))
        report['cases'][str(k)]=checked
        del model;gc.collect()
    report.update(status='verified_frontend_only',actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,original_missing_array_cases=112,
        actual_CUDA_confirmation_still_required=True,human_fit_accepted=False,goal_complete=False)
    write_json(root/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    a=p.parse_args();r=run(a.registration);print(json.dumps(dict(status=r['status'],passed=r['passed'])))
