"""Case-safe transport plus preserved readback of actual standalone parameters."""
from pathlib import Path
import hashlib
import time
import numpy as np
from brian2.core.variables import VariableView
from .standalone_arguments import prepare_case_safe_arguments, _write_receipt


def run_verified_argument_transport(device,run_args,*,receipt_path,**kwargs):
    start=time.monotonic();receipt_path=Path(receipt_path)
    command,receipt=prepare_case_safe_arguments(device,run_args,receipt_path)
    actual_values={};checks=[]
    try:
        result=device.run(run_args=command,**kwargs)
        for key,value in run_args.items():
            if not isinstance(key,VariableView):continue
            actual=np.asarray(key[:]).copy();expected=np.asarray(value,dtype=key.dtype)
            name=key.group_name+'.'+key.name
            passed=bool(np.all(actual==expected));actual_values[name]=actual
            checks.append(dict(variable=name,passed=passed,elements=int(actual.size)))
        payload=receipt_path.with_suffix('.readback.npz')
        with payload.open('xb') as stream:np.savez_compressed(stream,**actual_values)
        receipt.update(parameter_readback=checks,readback_payload=dict(file_name=payload.name,
            sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),bytes=payload.stat().st_size))
        if not all(v['passed'] for v in checks):raise ValueError('Actual standalone parameters differ from supplied arrays')
        receipt.update(status='device_run_completed_readback_verified',wall_seconds=time.monotonic()-start)
        _write_receipt(receipt_path,receipt)
        return result
    except Exception as exc:
        receipt.update(status='device_run_or_readback_failed',error_type=type(exc).__name__,
            wall_seconds=time.monotonic()-start)
        _write_receipt(receipt_path,receipt)
        raise
