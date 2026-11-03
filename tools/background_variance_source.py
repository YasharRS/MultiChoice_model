"""Derive explicit physical-background hooks from the qualified native worker.

Only declared model/gate/argument-audit hooks and model metadata differ.  Every
other worker function remains AST-identical; stripping these exact child hooks
must recover the qualified child AST.  The old source is never overwritten.
"""
import ast
import hashlib

PARENT_SHA256='421148a21de2e66d78e30ae149eab7d4b790e6495734a66e8711e125ecfbe67e'


def swap(text,old,new,count=1):
    if text.count(old)!=count:raise ValueError('Qualified variance hook differs: '+old[:80])
    return text.replace(old,new)


SAVE='''def save_batch(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit,actual_background):
    from behavioral.research.case_parallel_gpu import save_batch as preserved_save
    expected,eg,ev,ep,_,ea=batch_input(capsule,batch,cfg)
    if (not np.array_equal(expected,e) or eg!=gain or ev!=valid or ep!=parameters or ea!=audit):
        raise ValueError('Frozen sensory input/physical parameter/audit differs')
    metadata=preserved_save(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job)
    audit_path=Path(folder)/'background_variance.json';write(audit_path,audit)
    args_path=Path(folder)/'background_arguments.npz';np.savez_compressed(args_path,**actual_background)
    metadata.update(background_variance_sha256=sha(audit_path),background_variance_spec=audit['spec'],
        actual_background_arguments_sha256=sha(args_path))
    for path in (audit_path,args_path):metadata['artifacts'][path.name]=dict(bytes=path.stat().st_size,sha256=sha(path))
    if batch['phase']=='parameter_effect_anchor':
        anchor=Path(__file__).resolve().parents[2]/job['baseline_anchor']['relative_path']
        if sha(anchor)!=job['baseline_anchor']['sha256']:raise ValueError('Reference raw anchor changed')
        with np.load(anchor,allow_pickle=False) as a:old={n:a[n] for n in a.files}
        with np.load(Path(folder)/'activity.npz',allow_pickle=False) as a:new={n:a[n] for n in a.files}
        check=native_equal(old,new)
        if (not np.array_equal(old['input_evidence'],new['input_evidence'])
                or not np.array_equal(old['gain_hz'],new['gain_hz'])
                or check['passed'] or check['checks']['pool_counts'] or not check['checks']['time_ms']):
            raise ValueError('No demonstrated native noise sensitivity at identical sensory input; scientific gate, not technical retry')
        effect=Path(folder)/'background_effect.json'
        write(effect,dict(status='verified_same_input_parameter_response',eta=parameters.background_jump_scale,
            native_comparison=check,reference_anchor_sha256=sha(anchor),technical_not_an_extra_human_trial=True))
        metadata['artifacts'][effect.name]=dict(bytes=effect.stat().st_size,sha256=sha(effect))
    write(Path(folder)/'batch.json',metadata);return metadata
'''


def functions(text):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body
            if isinstance(n,ast.FunctionDef)}


def derive_worker(raw):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA256:raise ValueError('Exact qualified native parent required')
    original=raw.decode('utf-8')
    text=original.replace('Full2000-neuron Wang; explicit human-TRAIN-supervised sensory capsule.',
                          'Full2000-neuron Wang; frozen visual-only input and native background variance.')
    text=text.replace('bridge.wang_bo_capsule_v2','bridge.background_variance_capsule')
    text=text.replace('behavioral.research.wang_bo_plan','behavioral.research.background_variance_plan')
    text=swap(text,"BACKEND='two_gpu_native_Wang_BO_v29'","BACKEND='two_gpu_background_variance_v29'")
    hooks=[("'decision.extended_validation'","'decision.background_variance_validation'",1),
           ('from decision.extended import build_extended_network','from decision.background_variance import build_background_variance_network',1),
           ('model=build_extended_network(','model=build_background_variance_network(',1),
           ("'extended_runtime_v2'","'background_variance_runtime_v1'",2),
           ("optimized_circuit_parameters=['w_plus','inhibition_scale']","optimized_circuit_parameters=['background_jump_scale']",1),
           ("varied_sensory_parameters=['gain','contrast']","varied_sensory_parameters=[]",1)]
    for old,new,count in hooks:text=swap(text,old,new,count)
    before_run="            br.device.run(run_args=model.run_args(RateSchedule(schedule),parameters),results_directory='current_results',with_output=False)"
    after_run="            arguments=model.run_args(RateSchedule(schedule),parameters)\n            from behavioral.research.background_variance_runtime import snapshot\n            actual_background=snapshot(model,arguments,parameters)\n            br.device.run(run_args=arguments,results_directory='current_results',with_output=False)"
    text=swap(text,before_run,after_run)
    old_save='save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)'
    new_save='save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit,actual_background)'
    text=swap(text,old_save,new_save)
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='save_batch')
    lines=text.splitlines(keepends=True);text=''.join(lines[:node.lineno-1])+SAVE+'\n'+''.join(lines[node.end_lineno:])
    f0,f1=functions(original),functions(text)
    if set(f0)!=set(f1) or any(f0[n]!=f1[n] for n in f0 if n not in ('child','run_stage','save_batch')):
        raise ValueError('A protected native scheduling/replay/geometry/process function changed')
    reversed=text.replace(after_run,before_run).replace(new_save,old_save)
    for old,new,_ in reversed_hooks(hooks):reversed=reversed.replace(new,old)
    back=functions(reversed)
    if back['child']!=f0['child'] or back['run_stage']!=f0['run_stage']:
        raise ValueError('Undeclared native stepping or model scope change')
    return text.encode('utf-8')


def reversed_hooks(hooks):
    return hooks[::-1]
