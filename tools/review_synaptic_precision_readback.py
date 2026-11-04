"""Independent canonical-parameter and sensory-byte replay of saved GPU receipts."""
from pathlib import PurePosixPath
import hashlib
import numpy as np


def verify_receipt(inv,path,parameters,rates):
    record=inv.json(path)
    if (record['status']!='device_run_completed_readback_verified'
            or record['original_variable_names_preserved'] is not True
            or record['no_physical_parameter_or_equation_change'] is not True):
        raise ValueError('Verified case-safe transport required')
    parent=PurePosixPath(path).parent;payload=record['readback_payload']
    if PurePosixPath(payload['file_name']).name!=payload['file_name']:raise ValueError('Readback path escaped receipt directory')
    location=inv.get(str(parent/payload['file_name']));raw=location.read_bytes()
    if len(raw)!=payload['bytes'] or hashlib.sha256(raw).hexdigest()!=payload['sha256']:
        raise ValueError('Actual parameter readback payload changed')
    with np.load(location,allow_pickle=False) as arrays:values={n:arrays[n] for n in arrays.files}
    variable_records=[v for v in record['arrays'] if v['kind']=='VariableView']
    if {v['variable'] for v in variable_records}!=set(values):raise ValueError('Every actual argument array required')
    if len(record['parameter_readback'])!=len(values) or not all(x['passed'] for x in record['parameter_readback']):
        raise ValueError('Runtime parameter verification failed')
    def expected(variable):
        owner,field=variable.rsplit('.',1)
        if field=='rates':
            k=int(np.asarray(rates).shape[2])
            if k not in (3,4):raise ValueError('Declared three/four-choice rate geometry required')
            if 'background_e' in owner:
                # Original model: selected E cells receive2392Hz and the
                # nonselective E cells2400Hz, before the global background scale.
                result=[]
                for p in parameters:
                    result.extend([2392.*p['background_scale']]*(k*240))
                    result.extend([2400.*p['background_scale']]*(1600-k*240))
                return np.asarray(result,dtype=np.float64)
            if 'background_i' in owner:
                return np.repeat([2400.*p['background_scale'] for p in parameters],400)
            raise ValueError('Unknown native Poisson source')
        if owner.startswith('wang_e'):count=1600
        elif owner.startswith('wang_i'):count=400
        else:raise ValueError('Unexpected argument owner')
        mapper={'fit_wp':lambda p:p['effective_w_plus'],
            'fit_wm':lambda p:p['effective_w_minus'],
            'fit_tau_nmda':lambda p:p['tau_nmda_ms']/1000.,
            'fit_inhibition':lambda p:p['inhibition_scale'],
            'tau':lambda p:p['inhibitory_tau_ms' if owner.startswith('wang_i') else 'excitatory_tau_ms']/1000.,
            'fit_tau_ampa':lambda p:p['ampa_decay_ms']/1000.,
            'fit_tau_gaba':lambda p:p['gaba_decay_ms']/1000.,
            'fit_sensory_jump':lambda p:p['sensory_event_scale'],
            'fit_nmda_conductance':lambda p:p['nmda_conductance_scale'],
            'fit_recurrent_E':lambda p:p['recurrent_E_switch'],
            'fit_recurrent_I':lambda p:p['recurrent_I_switch']}
        if field not in mapper:raise ValueError('Undeclared runtime parameter '+field)
        return np.repeat([mapper[field](p) for p in parameters],count).astype(np.float64)
    for item in variable_records:
        name=item['variable'];wanted=expected(name);actual=values[name]
        np.testing.assert_allclose(actual,wanted,rtol=0,atol=1e-13)
        if actual.dtype!=np.dtype('float64') or actual.shape!=wanted.shape:raise ValueError('Full-replica parameter geometry differs')
        if item['filename']!=item['filename'].lower():raise ValueError('Case-sensitive runtime filename')
        if hashlib.sha256(actual.tobytes()).hexdigest()!=item['sha256']:
            raise ValueError('Actual parameter bytes differ from the official serialized argument')
    timed=[v for v in record['arrays'] if v['kind']=='TimedArray']
    rates=np.asarray(rates,dtype=np.float64)
    if rates.ndim!=3:raise ValueError('Time/replica/class schedule required')
    # The unchanged Wang input interface packs an extra zero-driven
    # nonselective pool for each replica before flattening replica/pool axes.
    packed=np.concatenate((rates,np.zeros((*rates.shape[:2],1))),axis=2).reshape(rates.shape[0],-1)
    if len(timed)!=1 or timed[0]['shape']!=list(packed.shape):raise ValueError('Exactly one aligned packed sensory schedule required')
    if timed[0]['sha256']!=hashlib.sha256(packed.tobytes()).hexdigest():
        raise ValueError('Actual serialized sensory schedule differs')
    return dict(passed=True,variable_arrays=len(values),sensory_shape=list(rates.shape),
                actual_runtime_parameters_independently_replayed=True)
