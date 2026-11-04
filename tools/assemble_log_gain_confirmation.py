"""Disjoint actual-R3 union and a locked one-physical-path gain realization.

No behavioral outcomes, parameter fitting, new trajectory or synthetic decision
is introduced. Input gain is dimensionless; it is not the 20Hz decision bound.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from copy import deepcopy
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.log_gain_native_api import DESIGN,BASE,read,sha,bind
from tools.v30_native_behavior_inputs import bound,load_paths
from tools.check_log_gain_finite_paths import gain_draw
from tools.kaggle_parallel_vision import write_json
from decision.synaptic_precision import SynapticCircuit


def canonical(setting):
    value=deepcopy(setting);value.pop('id',None)
    physical=SynapticCircuit.from_dict(value['circuit'])
    if set(value['circuit'])-set(physical.to_dict()):raise ValueError('Unknown physical circuit parameter')
    for n,v in value['circuit'].items():
        if v!=physical.to_dict()[n]:raise ValueError('Derived physical parameter differs')
    value['circuit']=physical.to_dict()
    return value


def checked_union(chunks,ids,policy,expected,reference_streams):
    """Reject foreign models, duplicate logical/physical paths or stream shifts."""
    rows=[];seen=set();physical=set()
    for entry,support in chunks:
        spec=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])
        values,streams=load_paths(spec,support,'3class',policy)
        if not entry['readout_eligible']:raise ValueError('An actual component control was not eligible')
        for row in values:
            logical=row['index'],row['repeat'];p=row['physical_native_path']
            actual=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            if logical in seen or actual in physical or canonical(row['setting'])!=canonical(expected):
                raise ValueError('Duplicate physical/logical path or changed model')
            if streams[logical]!=reference_streams[logical]:raise ValueError('Physical seed/slot/source/noise/label pairing differs')
            seen.add(logical);physical.add(actual);rows.append(row)
    if seen!={(i,r) for i in ids for r in range(3)}:raise ValueError('Full original420images with actualR3 required')
    return sorted(rows,key=lambda r:(r['index'],r['repeat']))


def assemble(bank_path,policy_path,output):
    cpu,tick=time.process_time(),time.monotonic();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent native union')
    reg=read(policy_path);design=bound(reg['design']);manifest=bound(reg['jobs_manifest']);bank=read(bank_path)
    if (bank['schema']!='verified_locked_log_gain_confirmation_components_R3_v30' or bank['status']!='verified'
            or bank['design']!=reg['design'] or bank['jobs_manifest']!=reg['jobs_manifest']
            or bank['native_data_paths']!=2880 or len(bank['candidates'])!=3 or len(bank['jobs'])!=3
            or any(j['status']!='verified' for j in bank['jobs'])):
        raise ValueError('All three exact independently verified full-physics banks required')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered analysis source changed: '+n)
    protocol=bound(reg['protocol']);fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    old=bound(reg['pilot_native_bank']);refbank=bound(reg['reference_native_bank'])
    if old['status']!='verified' or refbank['status']!='verified':raise ValueError('Independently verified old native paths required')
    reference_entry=next(c for c in refbank['candidates'] if c['point']=='100')
    ids=design['full_TRAIN_image_indices'];pilot=design['cached_pilot_image_indices'];remaining=design['new_component_image_indices']
    policy=manifest['jobs'][0]['decision_readout'];base=next(iter(design['jobs'].values()))['base']
    if (len(ids)!=420 or len(pilot)!=150 or len(remaining)!=270 or set(pilot)&set(remaining)
            or set(pilot)|set(remaining)!=set(ids) or not reference_entry['readout_eligible']):raise ValueError('Original disjoint coverage differs')
    reference_spec=dict(path=reference_entry['endpoint_path'],sha256=reference_entry['endpoint_sha256'])
    reference,streams=load_paths(reference_spec,ids,'3class',policy)
    if any(canonical(r['setting'])!=canonical(base) for r in reference) or {r['source_id'] for r in reference}!=set(fold['train_ids']):
        raise ValueError('Reference is not exact original source0 input/head/physics')
    components={1.:reference};proofs=[]
    for fraction in (.5,2.,1.25):
        entry=next(c for c in bank['candidates'] if c['common_gain_fraction']==fraction)
        expected=deepcopy(base);expected['gain']*=fraction
        if entry['image_indices']!=(ids if fraction==1.25 else remaining):raise ValueError('New component duplicated pilot or omitted sources')
        chunks=[(entry,entry['image_indices'])]
        if fraction!=1.25:
            cached=next(c for c in old['candidates'] if c['task']=='3class' and c['common_gain_fraction']==fraction)
            if cached['image_indices']!=pilot:raise ValueError('Cached pilot support differs')
            chunks.insert(0,(cached,pilot))
        components[fraction]=checked_union(chunks,ids,policy,expected,streams)
        proofs.append(dict(fraction=fraction,source_endpoints=[dict(path=c['endpoint_path'],sha256=c['endpoint_sha256']) for c,_ in chunks],actual_R3_paths=len(components[fraction])))
    fixed=bound(reg['locked_draw_policy'])
    if fixed['source']!=bind(ROOT/'tools/check_log_gain_finite_paths.py') or design['locked_alpha']!=1.:
        raise ValueError('Predeclared alpha/draw rule changed')
    tables={g:{(r['index'],r['repeat']):r for r in rr} for g,rr in components.items()};realized=[]
    for ref in reference:
        fraction=gain_draw(ref['index'],ref['repeat'],1.);row=tables[fraction][ref['index'],ref['repeat']]
        # Keep every actual choice/latency/gap/input/physical reference exactly.
        realized.append(dict(row,selected_gain_fraction=fraction,locked_population_alpha=1.,actual_component_path_selected=True))
    output.mkdir(parents=True);endpoints={'reference':reference_spec}
    for name,rows in [('low',components[.5]),('high',components[2.]),('constant_mean',components[1.25]),('variable_gain',realized)]:
        path=output/(name+'_full_TRAIN_endpoints.jsonl')
        with path.open('x',encoding='utf-8') as stream:
            for r in sorted(rows,key=lambda r:(r['index'],r['repeat'])):stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        endpoints[name]=bind(path)
    result=dict(schema='verified_locked_log_gain_full_ownTRAIN_R3_union_v30',status='verified',
        registration=bind(policy_path),design=reg['design'],new_native_bank=bind(bank_path),pilot_native_bank=reg['pilot_native_bank'],reference_native_bank=reg['reference_native_bank'],
        endpoints=endpoints,source_proofs=proofs,image_indices=ids,pilot_image_indices=pilot,complement_image_indices=remaining,
        actual_paths_per_full_arm=1260,new_actual_paths_in_native_bank=2880,reused_low_high_actual_paths=900,reused_reference_actual_paths=1260,
        new_neural_trajectories_from_assembly=0,selected_paths_are_not_additional_trials=True,
        dimensionless_gain_multipliers={'reference':16.,'low':8.,'high':32.,'constant_mean':20.},
        full_original_ownTRAIN_sources=84,head='80dac5c591ea3201765031cd3f090da826952cc6c764b9999ab938924a483405',
        native_policy=policy,locked_alpha=1.,readout_eligible=True,
        stochastic_law_scope='Primary equal-R3 realization uses predeclared per-image/repeat hashes for pooled marginal gain law. It does not identify or establish persistent person-level gain.',
        raw_human_outcomes_read=False,new_parameter_fits=0,held_evaluation_performed=False,final_R10_confirmation=False,
        best_replaced=False,human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','policy','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=assemble(a.bank,a.policy,a.output);print(json.dumps(dict(status=r['status'],paths_per_arm=1260)))
