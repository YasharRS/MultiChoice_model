"""Scope a new physical parameter experiment on the qualified native runtime.

Neuron build, clock, native stepping, replica dispatch, CPU/CUDA fixtures and
concurrent-device replay stay unchanged. New hooks audit one background rate
coefficient and save the actual arrays handed to Brian standalone execution.
"""
import ast
import hashlib
from pathlib import Path

PARENTS={
    'gpu':('behavioral/research/input_reliability_gpu.py','bbc5f5498ee9474e01326bcad4bdc977e5bac9f3b4a0a962fef0984e84060ad7'),
    'validation':('behavioral/research/input_reliability_validation.py','d8c85b99471947993f0564602679605424844e9dfd04ea27d758586c1c626ff0'),
    'collector':('tools/collect_input_reliability.py','1d92057367579654180cf31d9a952260a9e51672faf3e2d2b251ca5cddaa1db3'),
}


def swap(text,old,new,count=1):
    if text.count(old)!=count:raise ValueError('Qualified source marker differs: '+old[:100])
    return text.replace(old,new)


def replace_function(text,name,replacement):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+replacement.rstrip()+'\n'+''.join(lines[node.end_lineno:])


def derive(raw,kind):
    if hashlib.sha256(raw).hexdigest()!=PARENTS[kind][1]:raise ValueError('Exact qualified parent source required')
    text=raw.decode('utf-8').replace('input_reliability','background_drive')
    if kind=='gpu':
        text=swap(text,"job.get('recurrent_fitting') is not False","job.get('recurrent_fitting') is not True")
        text=swap(text,'recurrent_fitting=False,human_fitting=False','recurrent_fitting=True,human_fitting=False')
        text=swap(text,'optimized_circuit_parameters=[]',"optimized_circuit_parameters=['background_scale']")
        text=swap(text,'fixed_circuit_parameters=','reference_circuit_parameters=')
        text=replace_function(text,'save_batch',SAVE_BATCH)
        text=swap(text,"br.device.run(run_args=model.run_args(RateSchedule(schedule),parameters),results_directory='current_results',with_output=False)",
            "arguments=model.run_args(RateSchedule(schedule),parameters)\n            from behavioral.research.background_drive_runtime import snapshot\n            actual_background=snapshot(model,arguments,parameters)\n            br.device.run(run_args=arguments,results_directory='current_results',with_output=False)")
        text=swap(text,'save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)',
            'save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit,actual_background)')
        text=text.replace('Full native Wang with declared deterministic input-compression hooks.',
                          'Full native Wang with one declared background-drive coefficient.')
    elif kind=='validation':
        text=replace_function(text,'evidence',EVIDENCE)
        text=swap(text,"for b in plan['batches'][3:]:\n        for slot,item", "for b in plan['batches'][3:]:\n        if b['phase']!=DATA_PHASE:continue\n        for slot,item")
        text+='\n\n'+VERIFY_ARGUMENTS
    elif kind=='collector':
        text=text.replace('current_reliability_R1','current_background_R1').replace('reliability_design','background_design').replace('reliability_registration','background_registration')
        text=swap(text,"job.get('recurrent_fitting') is False","job.get('recurrent_fitting') is True")
        text=swap(text,"report['recurrent_fitting'] is (not repeated)","report['recurrent_fitting'] is True")
        text=swap(text,"report['optimized_circuit_parameters']==([] if repeated else ['w_plus','inhibition_scale','tau_nmda_ms','background_scale','selective_recurrence_scale','excitatory_tau_ms'])",
            "report['optimized_circuit_parameters']==['background_scale']")
        text=swap(text,"len(eligibility)==1",'len(eligibility)==3')
        text=swap(text,"report['fixed_circuit_parameters']","report['reference_circuit_parameters']")
        text=swap(text,"len(manifest['jobs'])==4","len(manifest['jobs'])==2")
        text=text.replace('Exact four-job sensory-reliability pilot required','Exact two-job intrinsic background pilot required')
        text=swap(text,"[batch['phase']]=hashlib.sha256(counts.tobytes()).hexdigest()",
                  "[setting['id']+'/'+batch['phase']]=hashlib.sha256(counts.tobytes()).hexdigest()")
        text=swap(text,"            require([r['slot'] for r in input_audit['trials']]==valid, 'Input audit slots differ')",
            "            require([r['slot'] for r in input_audit['trials']]==valid, 'Input audit slots differ')\n            from behavioral.research.background_drive_validation import verify_background_arguments,verify_parameter_effect\n            verify_background_arguments(inv,path,cfg,setting,meta)\n            if batch['phase']=='parameter_effect_anchor':verify_parameter_effect(inv,path,job,code)")
        text=swap(text,"            bg=entry['background_crossings'][baseline][h];pref=entry['preferred_controls'][baseline][h]\n",'')
        text=swap(text,"            for candidate in job['native_plan']['candidates']:\n                require(candidate['id'] not in seen",
            "            for candidate in job['native_plan']['candidates']:\n                bg=entry['background_crossings'][candidate['id']][h];pref=entry['preferred_controls'][candidate['id']][h]\n                require(candidate['id'] not in seen")
        text=text.replace('Paired full-stimulus R1 input-variability comparison; human fitting is separate',
                          'Paired full-stimulus R1 intrinsic background-drive comparison; human fitting is separate')
    else:raise ValueError('Unknown source derivation')
    ast.parse(text)
    return text.encode('utf-8')


SAVE_BATCH='''def save_batch(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit,actual_background):
    from behavioral.research.case_parallel_gpu import save_batch as preserved_save
    expected,eg,ev,ep,_,ea=batch_input(capsule,batch,cfg)
    if not np.array_equal(expected,e) or eg!=gain or ev!=valid or ep!=parameters or ea!=audit:
        raise ValueError('Replayed unchanged sensory input or coefficient differs')
    metadata=preserved_save(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job)
    arguments=Path(folder)/'background_arguments.npz'
    np.savez_compressed(arguments,**actual_background)
    path=Path(folder)/'background_drive.json';write(path,audit)
    metadata.update(background_drive_sha256=sha(path),background_drive_spec=audit['spec'],
        actual_background_arguments_sha256=sha(arguments))
    for artifact in (path,arguments):
        metadata['artifacts'][artifact.name]=dict(bytes=artifact.stat().st_size,sha256=sha(artifact))
    if batch['phase']=='parameter_effect_anchor':
        anchor=Path(__file__).resolve().parents[2]/job['baseline_anchor']['relative_path']
        if sha(anchor)!=job['baseline_anchor']['sha256']:raise ValueError('Reference anchor changed')
        with np.load(anchor,allow_pickle=False) as z:old={n:z[n] for n in z.files}
        from decision.runner import _array_payload
        check=native_equal(old,_array_payload(raw))
        if (not np.array_equal(old['input_evidence'],e) or float(old['gain_hz'])!=gain
                or check['passed'] or check['checks']['pool_counts'] or not check['checks']['time_ms']):
            raise ValueError('Actual background parameter has no verified native response effect on identical input')
        effect=Path(folder)/'background_effect.json'
        write(effect,dict(status='verified_same_input_parameter_response',scale=parameters.background_scale,
            reference_anchor_sha256=sha(anchor),native_comparison=check,technical_not_an_extra_human_trial=True))
        metadata['artifacts'][effect.name]=dict(bytes=effect.stat().st_size,sha256=sha(effect))
    write(Path(folder)/'batch.json',metadata);return metadata
'''

EVIDENCE='''def evidence(original,spec,item,task,classes,train_scale):
    """No call to producer: sensory evidence must be exactly unchanged."""
    mu=np.asarray(original,dtype=np.float64)
    if (set(spec)!={'scale'} or spec['scale'] not in (.975,1.,1.025)
            or mu.shape!=(30,len(classes)) or task not in ('3class','4class')
            or not np.isfinite(mu).all() or np.any(mu<0) or train_scale<=0):
        raise ValueError('Independent unchanged input identity differs')
    return mu.copy()
'''

VERIFY_ARGUMENTS='''def check_background_arrays(arrays,k,scale):
    if set(arrays)!={'background_e_hz','background_i_hz'} or k not in (3,4) or scale not in (.975,1.,1.025):
        raise ValueError('Actual physical parameter array identity differs')
    expected_e=np.concatenate([np.r_[np.full(k*240,2392.*scale),np.full(1600-k*240,2400.*scale)] for _ in range(20)])
    expected_i=np.full(8000,2400.*scale)
    for name,expected in [('background_e_hz',expected_e),('background_i_hz',expected_i)]:
        value=arrays[name]
        require(value.dtype==np.float64 and value.shape==expected.shape and np.array_equal(value,expected),
                'Actual standalone background parameter values differ')


def verify_background_arguments(inv,path,cfg,setting,meta):
    file=inv.get(path+'background_arguments.npz')
    require(sha(file)==meta['actual_background_arguments_sha256'],'Actual standalone argument binding differs')
    with np.load(file,allow_pickle=False) as z:arrays={n:z[n] for n in z.files}
    check_background_arrays(arrays,cfg.n_choices,setting['background_drive']['scale'])


def verify_parameter_effect(inv,path,job,code):
    with np.load(inv.get(code+job['baseline_anchor']['relative_path']),allow_pickle=False) as z:old={n:z[n] for n in z.files}
    with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as z:new={n:z[n] for n in z.files}
    require(np.array_equal(old['input_evidence'],new['input_evidence']) and np.array_equal(old['gain_hz'],new['gain_hz']),
            'Parameter sensitivity changes the sensory input')
    check=native_equal(old,new);saved=inv.json(path+'background_effect.json')
    require(not check['passed'] and not check['checks']['pool_counts'] and check['checks']['time_ms']
            and saved['native_comparison']==check and saved['status']=='verified_same_input_parameter_response'
            and saved['reference_anchor_sha256']==job['baseline_anchor']['sha256']
            and saved['technical_not_an_extra_human_trial'], 'Native background coefficient did not change the actual raw response')
'''


def materialize(root):
    for kind,(name,_) in PARENTS.items():
        target=Path(root)/name.replace('input_reliability','background_drive')
        raw=derive((Path(root)/name).read_bytes(),kind)
        if target.exists() and target.read_bytes()!=raw:raise FileExistsError('Do not replace an existing differing helper: '+str(target))
        target.write_bytes(raw)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
