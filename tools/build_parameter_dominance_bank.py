"""Three prespecified causal readouts of paired full-Wang parameter screens.

No new spikes, neural paths or human calibration. The source threshold outcomes
remain preserved. Derived views share their real physical native-path identity.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.parameter_screen import STAGE
from behavioral.research.readout_grid import evaluate
from behavioral.research.dominance_readout import population_order
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory


def registered_views(thresholds=(25.,)):
    thresholds=tuple(float(h) for h in thresholds)
    if thresholds not in ((25.,),(10.,15.,20.,25.,30.,35.,40.)):
        raise ValueError('Use fixed25Hz or the user-specified10-to40Hz sensitivity family')
    return [dict(id=(f'dominance-g{int(g*100):03d}' if thresholds==(25.,) else f'dominance-h{h:g}-g{int(g*100):03d}'),
                 rule='causal_activity_and_dominance',threshold_hz=h,margin_hz=5.,gate_fraction=g)
            for h in thresholds for g in (0.,.5,.75)]


def derive_rows(original,items,config,values,*,ref,seed,batch):
    records=[]
    for slot,item in enumerate(items):
        if item is None:continue
        row=dict(original[slot]);base=row['setting']
        candidate=base['id']+'-'+config['id']
        setting=dict(base,id=candidate,physical_candidate_id=base['id'],
            readout_rule=config['rule'],readout_gate_fraction=config['gate_fraction'],
            readout_margin_hz=config['margin_hz'])
        number=lambda key:float(values[key][slot]) if np.isfinite(values[key][slot]) else None
        row.update(candidate=candidate,setting=setting,threshold_hz=float(config['threshold_hz']),choice=int(values['choice'][slot]),
            tie=bool(values['tie'][slot]),timeout=bool(values['timeout'][slot]),
            L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,
            gap_hz=number('confidence_rate_gap_hz'),native_seed=seed,
            physical_native_path=dict(ref=ref,version=1,batch=batch,slot=slot,seed=seed),
            readout_gate_fraction=config['gate_fraction'],readout_margin_hz=config['margin_hz'],
            at_availability_gate=bool(values['at_availability_gate'][slot]))
        records.append(row)
    return records


def build(jobs,state,proof,output,thresholds=(25.,)):
    jobs,state,proof,output=map(Path,(jobs,state,proof,output))
    if output.exists():raise FileExistsError('Keep each source and readout derivation immutable')
    manifest=read(jobs);bank=read(proof)
    if bank['status']!='verified' or bank['jobs_manifest_sha256']!=sha(jobs) or len(manifest['jobs'])!=1:
        raise ValueError('One independently verified exact-version parameter-screen job required')
    job=manifest['jobs'][0];entry=bank['jobs'][0];task=job['tasks'][0]
    controls=job['native_plan']['stage']=='intrinsic_balance_controls'
    scope_ok=(controls and entry['intrinsic_control_coverage']['image_trials']==0 and entry['native_trials']==480) or (
        job['native_plan']['stage']==STAGE and entry['parameter_screen_coverage']['native_repeats_per_image']==3)
    if (not scope_ok or entry['ref']!=job['kernel_slug'] or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
        raise ValueError('Explicit R3 scope and unchanged real native paths required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,read(state)['jobs'][job['job']],state.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:raise ValueError('All source files must be preserved')
    original={(r['batch'],r['slot']):r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==25.}
    if len(original)!=entry['native_trials']:raise ValueError('Source readout views cannot be counted as native repetitions')
    configs=registered_views(thresholds);crossings={};preferred={};seen=set();count=0;output.mkdir(parents=True)
    destination=output/(task+'_endpoints.jsonl')
    with destination.open('x') as stream:
        for batch in job['native_plan']['batches']:
            prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
            inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
                results=evaluate(population_order(causal_rates(a['pool_counts'])),a['time_ms'],batch['setting']['window_ms'],configs)
            rows={s:original[batch['index'],s] for s,item in enumerate(batch['items']) if item is not None}
            for s in rows:
                key=batch['index'],s
                if key in seen:raise ValueError('An actual native path was duplicated')
                seen.add(key)
            for i,config in enumerate(configs):
                values={key:value[i] for key,value in results.items()}
                derived=derive_rows(rows,batch['items'],config,values,ref=job['kernel_slug'],seed=1729,batch=batch['index'])
                candidate=derived[0]['candidate']
                h=str(float(config['threshold_hz']))
                if batch['phase']=='background_control':crossings[candidate]={h:int(np.count_nonzero(~values['timeout']))}
                if batch['phase']=='rotating_control':preferred[candidate]={h:preferred_response(batch['items'],values['choice'],job['n_choices'])}
                for row in derived:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');count+=1
    if len(seen)!=entry['native_trials'] or count!=len(configs)*len(seen):raise ValueError('Incomplete readout coverage')
    eligibility={name:{h:value<=1 and preferred[name][h]['eligible'] for h,value in numbers.items()} for name,numbers in crossings.items()}
    coverage_key='intrinsic_control_coverage' if controls else 'parameter_screen_coverage'
    result=dict(schema='verified_intrinsic_control_dominance_bank_v1' if controls else 'verified_intrinsic_R3_dominance_bank_v1',status='verified',cohort_sha256=bank['cohort_sha256'],
        native_source_proof=str(proof.resolve()),native_source_proof_sha256=sha(proof),
        source_inventory_sha256=sha(inv.path),new_neural_simulations=0,registered_views=configs,
        full_human_fit_acceptance_met=False,views_are_not_independent_native_repetitions=True,
        human_fit_acceptance_criterion_changed=False,human_outcomes_used_for_readouts=False,
        causal_readout_sha256=sha(ROOT/'behavioral/research/readout_grid.py'),tool_sha256=sha(__file__),
        jobs=[dict(task=task,status='verified',endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),
            native_trials=len(seen),derived_endpoint_rows=count,threshold_eligibility=eligibility,
            background_crossings=crossings,preferred_controls=preferred,**{coverage_key:entry[coverage_key]})])
    if controls:result.update(human_fitting_allowed=False,neural_image_trials=0)
    if len(configs)>3:
        result.update(readout_sensitivity_after_fixed25_control_failure=True,
            sensitivity_scope='User-authorized10..40Hz readouts of already-saved full-neuron paths. Human outcomes were not consulted to define the family. Earlier fixed25Hz failures remain preserved.')
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threshold-sensitivity',action='store_true')
    a=p.parse_args();v=build(a.jobs,a.state,a.proof,a.output,(10.,15.,20.,25.,30.,35.,40.) if a.threshold_sensitivity else (25.,))
    print(json.dumps(dict(status=v['status'],new_neural_simulations=0)))
