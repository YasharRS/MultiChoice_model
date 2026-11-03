"""Declare the exact collector/controller adaptations for the separate control."""
from pathlib import Path


def collector(root):
    source=(Path(root)/'tools/collect_nmda_charge_nominal.py').read_text(encoding='utf-8')
    edits=[
        ('validation_evidence/nmda_charge','validation_evidence/recurrence'),
        ("'nmda_area_control_full_neuron_gpu_v29'","'true_recurrence_ablation_full_neuron_gpu_v29'"),
        ("job['nmda_area_points']","job['recurrence_points']"),
        ("for phase in ('background_control','rotating_control'):",
         "for phase in ('background_control','rotating_g1','rotating_g4','rotating_g16','rotating_g64'):"),
        ("                counts,clock=raw['pool_counts'],raw['time_ms']",
         "                gain=0. if phase=='background_control' else float(phase.rsplit('g',1)[1])\n                if meta['gain']!=gain or any(v['gain']!=gain for v in meta['items']):raise ValueError('Prospective nominal gain differs')\n                counts,clock=raw['pool_counts'],raw['time_ms']"),
        ("expected_rates(meta['items'],k)[:,0,:]","expected_rates(meta['items'],k)[:,0,:]*gain"),
        ("measured=dict(phase=phase,parameters=meta['parameters'],raw=bind(inv.get(p+'activity.npz')))",
         "measured=dict(phase=phase,gain=gain,parameters=meta['parameters'],raw=bind(inv.get(p+'activity.npz')))"),
        ("'independently_verified_full_Wang_NMDA_charge_nominal_bank_v29'", "'independently_verified_true_recurrence_nominal_bank_v29'"),
        ('new_native_control_paths=160','new_native_control_paths=400'),
        ("eligible=sum(c['nominal_control_eligible'] for j in result['jobs'] for c in j['cases'])",
         "eligible=sum(v['eligible'] for j in result['jobs'] for c in j['cases'] for v in c['nominal_eligibility_by_gain'])"),
    ]
    for old,new in edits:
        if old not in source:raise ValueError('Unknown retained collector shape: '+old)
        source=source.replace(old,new)
    start=source.index('        cases=[]\n')
    end=source.index('        results.append(',start)
    source=source[:start]+'''        cases=[]
        for params in job['recurrence_points']:
            bg=next(v for v in nominal if v['parameters']==params and v['phase']=='background_control')
            prefs=[v for v in nominal if v['parameters']==params and v['phase']!='background_control']
            if {v['gain'] for v in prefs}!=set(job['nominal_gains']):raise ValueError('Every prospective drive required')
            cases.append(dict(parameters=params,background_crossings=bg['background_crossings'],
                nominal_eligibility_by_gain=[dict(gain=v['gain'],preferred_control=v['preferred_control'],
                    eligible=bg['background_crossings']<=1 and v['preferred_control']['eligible']) for v in prefs],
                native_control_paths=100,new_image_paths=0,raw=[bg['raw']]+[v['raw'] for v in prefs],
                untuned_failure_does_not_establish_recurrent_necessity=True))
'''+source[end:]
    return source.encode('utf-8')


def controller(root):
    source=(Path(root)/'tools/monitor_nmda_charge_nominal.py').read_text(encoding='utf-8')
    edits=[('nominal_controller.json','recurrence_controller.json'),('nominal_controller_logs','recurrence_controller_logs'),
        ('finite_NMDA_charge_nominal_controller_v29','finite_true_recurrence_canary_controller_v29'),
        ('tools/collect_nmda_charge_nominal.py','tools/collect_recurrence_nominal.py'),
        ("status='nominal_bank_verified'","status='recurrence_bank_verified'"),
        ("phase='awaiting_prospective_choice_experiment_if_qualified'","phase='awaiting_preregistered_fair_behavioral_tuning'"),
        ("eligible_cases=sum(c['nominal_control_eligible'] for j in result['jobs'] for c in j['cases'])",
         "eligible_cases=sum(v['eligible'] for j in result['jobs'] for c in j['cases'] for v in c['nominal_eligibility_by_gain'])")]
    for old,new in edits:
        if source.count(old)!=1:raise ValueError('Unknown retained controller shape: '+old)
        source=source.replace(old,new)
    return source.encode('utf-8')


def materialize(root):
    root=Path(root)
    for name,data in (('tools/collect_recurrence_nominal.py',collector(root)),
                      ('tools/monitor_recurrence_nominal.py',controller(root))):
        path=root/name
        if path.exists():
            if path.read_bytes()!=data:raise ValueError('Never overwrite a changed control source: '+name)
        else:path.write_bytes(data)
