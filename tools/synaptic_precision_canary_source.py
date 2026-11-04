"""Derive the two-device physics/nominal probe without changing its parent."""
import ast
from pathlib import Path

HELPERS='''

def nominal_controls(model,cfg,root,gpu,job):
    from decision.synaptic_precision import SynapticCircuit,mean_matched_schedule
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport
    from decision.runner import _array_payload
    from decision.readout import causal_rates
    from behavioral.research.case_locked_readout import apply_policy
    from behavioral.research.control_eligibility import preferred_response
    import brian2 as br
    p=SynapticCircuit.from_dict(job['nominal_points'][gpu]);k=cfg.n_choices
    folder=root/f'gpu{gpu}'/'nominal';folder.mkdir();records=[]
    for phase in ('background_control','rotating_control'):
        reference=np.zeros((30000,20,k));items=[]
        for slot in range(20):
            target=slot%(k+1)-1
            kind='background' if phase=='background_control' else 'equal' if target<0 else 'preferred'
            rates=np.zeros(k)
            if kind!='background':rates[:]=40.
            if kind=='preferred':
                rates[:]=40*(1.-.256/(k-1));rates[target]=40*(1.+.256)
            reference[500:10500,slot,:]=rates
            items.append(dict(control=kind,preferred=target,slot=slot))
        physical=mean_matched_schedule(RateSchedule(reference),cfg,p)
        path=folder/phase;path.mkdir()
        write(root/f'gpu{gpu}'/'nominal_progress.json',dict(phase=phase,parameters=p.to_dict()))
        start=time.monotonic()
        run_verified_argument_transport(br.device,model.run_args(physical,p),
            receipt_path=path/'arguments.json',results_directory='nominal_current',with_output=False)
        end=time.monotonic();raw=_array_payload(model.collect());counts=raw['pool_counts'];clock=raw['time_ms']
        if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
                or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
            raise ValueError('Full native nominal clock/geometry required; silence stays valid')
        decoded=apply_policy(causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.),clock,
            job['decision_readout'],window_ms=1000.)
        np.savez_compressed(path/'activity.npz',**raw,reference_rates_hz=reference[500],physical_rates_hz=physical.rates_hz[500])
        np.savez_compressed(path/'readout.npz',**decoded)
        value=dict(phase=phase,parameters=p.to_dict(),items=items,config=cfg.to_dict(),
            replicas=20,actual_neurons_per_replica=2000,decision_readout=job['decision_readout'],
            native_seed=1729,native_start=start,native_end=end,native_seconds=end-start,
            new_image_paths=0,native_control_paths=20,activity_sha256=sha(path/'activity.npz'),
            readout_sha256=sha(path/'readout.npz'),arguments_sha256=sha(path/'arguments.json'))
        if phase=='background_control':value['background_crossings']=int(np.count_nonzero(~decoded['timeout']))
        else:value['preferred_response']=preferred_response(items,decoded['choice'],k)
        write(path/'batch.json',value);records.append(value)
    return records


def old_anchor_and_nominal_checks(job,k,arrays,workers):
    spec=job['nominal_anchor'];code_root=Path(__file__).resolve().parents[2]
    path=(code_root/spec['relative_path']).resolve()
    if not path.is_relative_to(code_root) or sha(path)!=spec['sha256']:raise ValueError('Old actual default anchor changed')
    with np.load(path,allow_pickle=False) as a:reference={n:a[n] for n in a.files}
    original=native_equal(reference,arrays[0,'sequential'])
    if not original['passed']:raise ValueError('Default synaptic graph changed original actual20replica spikes')
    overlap=min(w['timings']['parallel']['end'] for w in workers)-max(w['timings']['parallel']['start'] for w in workers)
    if overlap<=0:raise ValueError('No actual native-device overlap')
    nominal=[]
    for worker in workers:
        rows=worker['nominal_controls'];bg=next(v for v in rows if v['phase']=='background_control')
        pref=next(v for v in rows if v['phase']=='rotating_control')
        nominal.append(dict(parameters=bg['parameters'],background_crossings=bg['background_crossings'],
            preferred_control=pref['preferred_response'],
            nominal_control_eligible=bg['background_crossings']<=1 and pref['preferred_response']['eligible']))
    return dict(original_default_replay=original,physical_overlap_seconds=overlap,nominal_cases=nominal,
        new_native_control_paths=80,new_image_paths=0,human_fit_accepted=False,goal_complete=False)

'''

EDITS=(
    ("'decision.extended_validation'","'decision.synaptic_precision_validation'"),
    ('min(600,deadline-time.monotonic())','min(1200,deadline-time.monotonic())'),
    ('from decision.extended import ExtendedCircuit,build_extended_network',
     'from decision.synaptic_precision import SynapticCircuit as ExtendedCircuit,build_synaptic_network as build_extended_network\n    from decision.standalone_argument_readback import run_verified_argument_transport'),
    ("        start=time.monotonic();br.device.run(run_args=model.run_args(schedule,ExtendedCircuit()),results_directory=phase,with_output=False);end=time.monotonic()",
     "        start=time.monotonic()\n        run_verified_argument_transport(br.device,model.run_args(schedule,ExtendedCircuit()),receipt_path=folder/(phase+'_arguments.json'),results_directory=phase,with_output=False)\n        end=time.monotonic()"),
    ("    report=dict(status='complete',k=k,gpu=payload['gpu']",
     "    controls=nominal_controls(model,cfg,root,payload['gpu'],payload['job'])\n    report=dict(status='complete',k=k,gpu=payload['gpu']"),
    ("    write(folder/'report.json',report);return report",
     "    report['nominal_controls']=controls\n    write(folder/'report.json',report);return report"),
    ("schema='full_wang_dual_gpu_probe_v1'","schema='full_Wang_synaptic_precision_nominal_v30'"),
    ('        for k in (3,4):',"        for k in (job['n_choices'],):"),
    ('reference=str(validation_dir)))','reference=str(validation_dir),job=job))'),
    ("            sequential=sum(w['timings']['sequential']['native_seconds'] for w in workers)",
     "            nominal=old_anchor_and_nominal_checks(job,k,arrays,workers)\n            sequential=sum(w['timings']['sequential']['native_seconds'] for w in workers)"),
    ('measured_native_only_speedup=sequential/parallel,compilation_excluded_from_speedup=True)',
     'measured_native_only_speedup=sequential/parallel,compilation_excluded_from_speedup=True,nominal=nominal)'),
)


def derive(root):
    raw=(Path(root)/'behavioral/research/dual_gpu.py').read_text(encoding='utf-8-sig');result=raw
    for old,new in EDITS:
        if result.count(old)!=1:raise ValueError('Retained physical probe shape changed: '+old)
        result=result.replace(old,new)
    reverse=result
    for old,new in reversed(EDITS):reverse=reverse.replace(new,old)
    if ast.dump(ast.parse(reverse))!=ast.dump(ast.parse(raw)):
        raise ValueError('Undeclared retained physics/coordination change')
    return result.replace("if __name__=='__main__':",HELPERS+"\nif __name__=='__main__':").encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];target=root/'behavioral/research/synaptic_precision_nominal.py'
    if target.exists():raise FileExistsError('Preserve immutable physical probe')
    target.write_bytes(derive(root))
