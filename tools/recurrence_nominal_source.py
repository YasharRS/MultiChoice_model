"""Derive a separate on/off canary; retained device/replay logic is immutable."""
import ast
from pathlib import Path


HELPERS = '''
def nominal_programs(k,gains):
    if k not in (3,4) or gains!=[1.,4.,16.,64.]:raise ValueError('Unregistered nominal program')
    for phase,gain in [('background_control',0.)]+[('rotating_g'+str(int(g)),g) for g in gains]:
        rates=np.zeros((20,k));items=[]
        for slot in range(20):
            target=slot%(k+1)-1
            kind='background' if phase=='background_control' else 'equal' if target<0 else 'preferred'
            item=dict(control=kind,preferred=target,slot=slot,gain=gain)
            if kind!='background':rates[slot]=40.*gain
            if kind=='preferred':
                rates[slot]=40.*gain*(1.-.256/(k-1));rates[slot,target]=40.*gain*(1.+.256)
            items.append(item)
        if not np.isfinite(rates).all() or np.any(rates<0) or np.max(rates)*.1/1000>1:
            raise ValueError('Poisson Hz domain exceeded; no clipping')
        yield phase,gain,rates,items


def run_nominal_controls(model,cfg,root,gpu,job):
    from decision.inputs import RateSchedule
    from decision.recurrence_ablation import RecurrenceCircuit
    from decision.runner import _array_payload
    from decision.readout import causal_rates
    from behavioral.research.case_locked_readout import apply_policy
    from behavioral.research.control_eligibility import preferred_response
    parameters=RecurrenceCircuit.from_dict(job['recurrence_points'][gpu])
    if [p['recurrence_disabled'] for p in job['recurrence_points']]!=[False,True]:
        raise ValueError('One complete on and one complete off arm required')
    gains=job['nominal_gains']
    if gains!=[1.,4.,16.,64.]:raise ValueError('Prospective label-free nominal drive range changed')
    folder=root/f'gpu{gpu}'/'nominal';folder.mkdir();saved=[];k=cfg.n_choices
    for phase,gain,rates,items in nominal_programs(k,gains):
        tape=np.zeros((30000,20,k));tape[500:10500]=rates
        path=folder/phase;path.mkdir()
        write(root/f'gpu{gpu}'/'nominal_progress.json',dict(phase=phase,gain=gain,parameters=parameters.to_dict()))
        start=time.monotonic();br=__import__('brian2')
        br.device.run(run_args=model.run_args(RateSchedule(tape),parameters),results_directory='nominal_current',with_output=False)
        end=time.monotonic();raw=_array_payload(model.collect());counts=raw['pool_counts'];clock=raw['time_ms']
        if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
                or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
            raise ValueError('Full neuronal clock/geometry required; silence is a valid result')
        decoded=apply_policy(causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.),clock,
            job['decision_readout'],window_ms=1000.)
        np.savez_compressed(path/'activity.npz',**raw,stimulus_rates_hz=rates)
        np.savez_compressed(path/'readout.npz',**decoded)
        value=dict(phase=phase,gain=gain,parameters=parameters.to_dict(),items=items,actual_neurons_per_replica=2000,
            replicas=20,native_seed=1729,config=cfg.to_dict(),decision_readout=job['decision_readout'],
            native_start=start,native_end=end,native_seconds=end-start,new_image_paths=0,
            native_control_paths=20,activity_sha256=sha(path/'activity.npz'),readout_sha256=sha(path/'readout.npz'))
        if phase=='background_control':value['background_crossings']=int(np.count_nonzero(~decoded['timeout']))
        else:value['preferred_response']=preferred_response(items,decoded['choice'],k)
        write(path/'batch.json',value);saved.append(value)
    return saved


def old_anchor_and_nominal_checks(job,k,arrays,workers):
    spec=job['nominal_anchor'];code_root=Path(__file__).resolve().parents[2]
    path=(code_root/spec['relative_path']).resolve()
    if not path.is_relative_to(code_root) or sha(path)!=spec['sha256']:
        raise ValueError('Bound original full20-replica nominal anchor changed')
    with np.load(path,allow_pickle=False) as a:reference={n:a[n] for n in a.files}
    original=native_equal(reference,arrays[0,'sequential'])
    if not original['passed']:raise ValueError('Switch-on changed original full2000-neuron activity')
    start=max(w['timings']['parallel']['start'] for w in workers)
    end=min(w['timings']['parallel']['end'] for w in workers)
    if end<=start:raise ValueError('Distinct physical devices did not overlap')
    summaries=[]
    for worker in workers:
        rows=worker['nominal_controls'];gpu=worker['gpu']
        if len(rows)!=5 or {v['phase'] for v in rows}!={'background_control','rotating_g1','rotating_g4','rotating_g16','rotating_g64'}:
            raise ValueError('Every prospective drive/control case required')
        if any(v['parameters']!=job['recurrence_points'][gpu] for v in rows):
            raise ValueError('On/off parameters changed')
        bg=next(v for v in rows if v['phase']=='background_control')
        summaries.append(dict(parameters=bg['parameters'],background_crossings=bg['background_crossings'],
            preferred_controls=[dict(gain=v['gain'],response=v['preferred_response'])
                for v in rows if v['phase']!='background_control']))
    return dict(original_default_replay=original,original_anchor=spec,physical_overlap_seconds=end-start,
        nominal_cases=summaries,new_native_control_paths=200,new_native_image_paths=0,
        failed_untuned_control_is_not_recurrent_necessity=True,human_fit_accepted=False,goal_complete=False)

'''

EDITS=(
    ("'decision.nmda_charge_validation'", "'decision.recurrence_ablation_validation'"),
    ('from decision.nmda_charge import ExtendedCircuit,build_extended_network',
     'from decision.recurrence_ablation import RecurrenceCircuit as ExtendedCircuit,build_recurrence_network as build_extended_network'),
    ("schema='full_Wang_NMDA_area_nominal_canary_v29'", "schema='full_Wang_true_recurrence_canary_v29'"),
)


def derive(root):
    text=(Path(root)/'behavioral/research/nmda_charge_nominal.py').read_text(encoding='utf-8')
    start=text.index('def run_nominal_controls(')
    end=text.index("if __name__=='__main__':",start)
    changed=text[:start]+HELPERS+'\n'+text[end:]
    for old,new in EDITS:
        if changed.count(old)!=1:raise ValueError('Retained nominal source shape changed: '+old)
        changed=changed.replace(old,new)
    original={n.name:n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    nodes={n.name:n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef)}
    reverted=changed
    for old,new in reversed(EDITS):reverted=reverted.replace(new,old)
    restored={n.name:n for n in ast.parse(reverted).body if isinstance(n,ast.FunctionDef)}
    for name in ('wait_file','native_equal','validate_native_geometry','child','run_stage'):
        if ast.dump(original[name])!=ast.dump(restored[name]):
            raise ValueError('Undeclared physical process/replay change: '+name)
    return changed.encode('utf-8')


def materialize(root):
    path=Path(root)/'behavioral/research/recurrence_nominal.py';data=derive(root)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Never replace an existing worker')
    else:path.write_bytes(data)
    return path
