"""Case-safe array transport for the pinned Brian2CUDA command-line parser.

Brian2CUDA1.0b1 lowercases the *value*, including a relative array filename.
Keep model/variable names unchanged and serialize identical official Brian2
argument bytes under lowercase relative filenames. No numerical operation or
parameter transformation is performed here.
"""
from collections.abc import Mapping
from pathlib import Path
import hashlib
import json
import os
import re
import time
import numpy as np
from filelock import FileLock
from brian2.core.variables import VariableView
from brian2.input.timedarray import TimedArray


def _write_receipt(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp-'+str(os.getpid()))
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def prepare_case_safe_arguments(device,run_args,receipt_path):
    if not isinstance(run_args,Mapping):raise TypeError('Dimension-checked argument mapping required')
    receipt_path=Path(receipt_path)
    if receipt_path.exists():raise FileExistsError('Preserve every standalone-argument receipt')
    project=Path(device.project_dir).resolve();folder=project/'static_arrays';folder.mkdir(parents=True,exist_ok=True)
    command,records=[],[]
    for key,value in run_args.items():
        if isinstance(key,VariableView):
            name,string_value,value_name,array=device._prepare_variableview_run_arg(key,value)
            kind='VariableView'
        elif isinstance(key,TimedArray):
            name,string_value,value_name,array=device._prepare_timed_array_run_arg(key,value)
            kind='TimedArray'
        else:raise TypeError('Only the original Brian2 VariableView/TimedArray keys are accepted')
        if not np.isfinite(array).all():raise ValueError('Nonfinite standalone argument')
        item=dict(variable=name,kind=kind,shape=list(array.shape),dtype=str(array.dtype),
                  original_filename=value_name)
        if value_name:
            if not re.fullmatch(r'[A-Za-z0-9_.]+',value_name):raise ValueError('Unexpected Brian2 array filename')
            safe_name=value_name.lower();path=(folder/safe_name).resolve()
            if path.parent!=folder.resolve():raise ValueError('Array path escaped its compiled project')
            payload=array.tobytes(order='C')
            with FileLock(str(path)+'.lock'):
                if path.exists():
                    if path.read_bytes()!=payload:raise ValueError('Conflicting content-addressed argument file')
                else:
                    temporary=path.with_name(path.name+'.tmp-'+str(os.getpid()))
                    temporary.write_bytes(payload);os.replace(temporary,path)
            string_value='static_arrays/'+safe_name
            item.update(filename=safe_name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),
                        exact_official_serialized_bytes=True)
        else:item.update(scalar_value=string_value)
        command.append(name+'='+string_value);records.append(item)
    receipt=dict(schema='case_safe_Brian2CUDA_array_transport_v29',status='materialized',
        original_variable_names_preserved=True,argument_order_preserved=True,
        no_physical_parameter_or_equation_change=True,arrays=records)
    _write_receipt(receipt_path,receipt)
    return command,receipt


def run_with_case_safe_arrays(device,run_args,*,receipt_path,**kwargs):
    tick=time.monotonic();command,receipt=prepare_case_safe_arguments(device,run_args,receipt_path)
    try:
        result=device.run(run_args=command,**kwargs)
        readback=[]
        # The normal Brian2 run() invalidates these VariableView caches when it
        # parses the original names on the left side of each command argument.
        for key,value in run_args.items():
            if not isinstance(key,VariableView):continue
            expected=np.asarray(value,dtype=key.dtype);actual=np.asarray(key[:])
            same=bool(np.all(actual==expected))
            readback.append(dict(variable=key.group_name+'.'+key.name,passed=same,
                                 elements=int(actual.size)))
            if not same:raise ValueError('Standalone parameter readback differs: '+key.name)
        receipt.update(status='device_run_completed_readback_verified',parameter_readback=readback,
                       wall_seconds=time.monotonic()-tick)
        _write_receipt(receipt_path,receipt)
        return result
    except Exception as exc:
        receipt.update(status='device_run_or_readback_failed',error_type=type(exc).__name__,
                       wall_seconds=time.monotonic()-tick)
        _write_receipt(receipt_path,receipt)
        raise
