"""Explicitly extend the retained two-device physical probe with nominal cases."""
import ast
from pathlib import Path

HELPERS = '''

def run_nominal_controls(model,cfg,root,gpu,job):
    from decision.inputs import RateSchedule
    from decision.nmda_charge import ExtendedCircuit
    from decision.runner import _array_payload
    from decision.readout import causal_rates
    from behavioral.research.case_locked_readout import apply_policy
    from behavioral.research.control_eligibility import preferred_response
    points=job['nmda_area_points']
    if len(points)!=2 or [p['tau_nmda_ms'] for p in points]!=[75.,150.]:
        raise ValueError('Both exact prospective isolated-area points required')
    parameters=ExtendedCircuit.from_dict(points[gpu])
    folder=root/f'gpu{gpu}'/'nominal';folder.mkdir()
    saved=[];k=cfg.n_choices
    for phase in ('background_control','rotating_control'):
        rates=np.zeros((20,k));items=[]
        for slot in range(20):
            target=slot%(k+1)-1
            kind='background' if phase=='background_control' else 'equal' if target<0 else 'preferred'
            item=dict(control=kind,preferred=target,slot=slot)
            if kind!='background':rates[slot]=40.
            if kind=='preferred':
                rates[slot]=40.*(1.-.256/(k-1));rates[slot,target]=40.*(1.+.256)
            items.append(item)
        tape=np.zeros((30000,20,k));tape[500:10500]=rates
        path=folder/phase;path.mkdir()
        write(root/f'gpu{gpu}'/'nominal_progress.json',dict(phase=phase,tau_nmda_ms=parameters.tau_nmda_ms,
            nmda_conductance_scale=parameters.nmda_conductance_scale))
        start=time.monotonic()
        br=__import__('brian2')
        br.device.run(run_args=model.run_args(RateSchedule(tape),parameters),results_directory='nominal_current',with_output=False)
        end=time.monotonic();raw=_array_payload(model.collect());counts=raw['pool_counts'];clock=raw['time_ms']
        if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
                or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
            raise ValueError('Full nominal neural clock/geometry required; zero activity stays valid')
        decoded=apply_policy(causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.),clock,
            job['decision_readout'],window_ms=1000.)
        np.savez_compressed(path/'activity.npz',**raw,stimulus_rates_hz=rates)
        np.savez_compressed(path/'readout.npz',**decoded)
        value=dict(phase=phase,parameters=parameters.to_dict(),items=items,actual_neurons_per_replica=2000,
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
        raise ValueError('Bound actual original default nominal anchor changed')
    with np.load(path,allow_pickle=False) as a:reference={n:a[n] for n in a.files}
    original=native_equal(reference,arrays[0,'sequential'])
    if not original['passed']:raise ValueError('New default changed original full20replica neural spikes')
    start=max(w['timings']['parallel']['start'] for w in workers)
    end=min(w['timings']['parallel']['end'] for w in workers)
    if end<=start:raise ValueError('Distinct physical devices did not overlap in native computation')
    summaries=[]
    for worker in workers:
        rows=worker['nominal_controls']
        if len(rows)!=2 or {v['phase'] for v in rows}!={'background_control','rotating_control'}:
            raise ValueError('Complete prospective nominal cases required')
        bg=next(v for v in rows if v['phase']=='background_control')
        pref=next(v for v in rows if v['phase']=='rotating_control')
        summaries.append(dict(parameters=bg['parameters'],background_crossings=bg['background_crossings'],
            preferred_control=pref['preferred_response'],
            nominal_control_eligible=bg['background_crossings']<=1 and pref['preferred_response']['eligible']))
    return dict(original_default_replay=original,original_anchor=spec,physical_overlap_seconds=end-start,
        nominal_cases=summaries,new_native_control_paths=80,new_native_image_paths=0,
        human_fit_accepted=False,goal_complete=False)

'''

EDITS = (
    ("'decision.extended_validation'", "'decision.nmda_charge_validation'"),
    ('from decision.extended import ExtendedCircuit,build_extended_network',
     'from decision.nmda_charge import ExtendedCircuit,build_extended_network'),
    ('    report=dict(status=\'complete\',k=k,gpu=payload[\'gpu\']',
     "    controls=run_nominal_controls(model,cfg,root,payload['gpu'],payload['job'])\n    report=dict(status='complete',k=k,gpu=payload['gpu']"),
    ("    write(folder/'report.json',report);return report",
     "    report['nominal_controls']=controls\n    write(folder/'report.json',report);return report"),
    ("schema='full_wang_dual_gpu_probe_v1'", "schema='full_Wang_NMDA_area_nominal_canary_v29'"),
    ('        for k in (3,4):', "        for k in (job['n_choices'],):"),
    ("deadline=deadline-300,reference=str(validation_dir)))",
     "deadline=deadline-300,reference=str(validation_dir),job=job))"),
    ("            sequential=sum(w['timings']['sequential']['native_seconds'] for w in workers)",
     "            nominal=old_anchor_and_nominal_checks(job,k,arrays,workers)\n            sequential=sum(w['timings']['sequential']['native_seconds'] for w in workers)"),
    ("measured_native_only_speedup=sequential/parallel,compilation_excluded_from_speedup=True)",
     "measured_native_only_speedup=sequential/parallel,compilation_excluded_from_speedup=True,nominal=nominal)"),
)


def derive(root):
    raw = (Path(root)/'behavioral/research/dual_gpu.py').read_text(encoding='utf-8-sig')
    result = raw
    for old, new in EDITS:
        if result.count(old) != 1:
            raise ValueError('Unknown retained two-device probe shape: '+old)
        result = result.replace(old,new)
    reverse = result
    for old,new in reversed(EDITS):
        reverse=reverse.replace(new,old)
    if ast.dump(ast.parse(reverse)) != ast.dump(ast.parse(raw)):
        raise ValueError('An undeclared retained physical probe operation changed')
    needle="if __name__=='__main__':"
    if result.count(needle)!=1:
        raise ValueError('Unknown child entry point')
    return result.replace(needle,HELPERS+'\n'+needle).encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    target=root/'behavioral/research/nmda_charge_nominal.py'
    if target.exists():raise FileExistsError('Preserve existing physical worker source')
    target.write_bytes(derive(root))
