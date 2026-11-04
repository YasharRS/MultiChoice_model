"""Five isolated readout probes on exact protected, already simulated R3 paths.

This is a TRAIN sensitivity block, not held selection or new circuit repeats.
Only the native readout changes; original trajectories and parameters do not.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.protected_kinetic_api import read,bind,sha,BASE
from tools.screen_protected_kinetic_choices import inputs,bound,readiness
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from behavioral.research.case_locked_readout import apply_policy,row_metadata
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.population_gain_fit import metrics,objective
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from decision.readout import causal_rates

REG=ROOT/'research/PROTECTED_CACHED_READOUT_PROBES_20261104_v30.json'
OLD='20261031t201300z-incumbent-wang-20261103t103824z'
NEW='goal30-protected-N120-images-20261104t174900z'


def policies():
    base=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    return dict(reference=base,later_gate=dict(base,gate_fraction=.5),
        longer_dwell=dict(base,dwell_ms=100.),positive_margin=dict(base,margin_hz=5.),
        higher_threshold=dict(base,threshold_hz=30.))


def register():
    if REG.exists():raise FileExistsError('Preserve prospective readout probes')
    w=ROOT.parent/'work/kaggle_parallel_vision';old=w/OLD
    proof=BASE/'protected_temporal_transfer_review_01.json'
    if read(proof)['status']!='verified_diagnostic_not_fit':raise ValueError('Independent bottleneck review first')
    jobs=ROOT/'dist/kaggle_parallel_vision'/OLD/'jobs_manifest.json';job=read(jobs)['jobs'][0]
    state=old/'terminal_deployment_01.json';saved=read(state)['jobs'][job['job']]
    if saved['status']!='COMPLETE' or saved['version_number']!=1:raise ValueError('Exact preserved terminal native paths only')
    result=dict(schema='prospective_exact_protected_cached_causal_readout_probes_v30',
        status='registered_before_new_readout_decoding',recorded_at=datetime.now(timezone.utc).isoformat(),
        independent_temporal_diagnostic=bind(proof),policies=policies(),jobs_manifest=bind(jobs),
        terminal_state=bind(state),inventory=bind(old/'artifact_inventory'/(job['job']+'.json')),
        verified_bank=bind(old/'verified_03/comparison.json'),choice_bank=bind(w/NEW/'verified_images_01/comparison.json'),
        scope='Exactprotected9506 source0ownTRAIN135images/27sources/R3, originalbaseline tau100. Everynoise/version/slot remainsaligned. Only five one-factor readout probes; noheld outcomes,observerfit or finalselection.',
        eligibility='Original background <=1/20 and preferred_response eligibility on all nominal rotating controls at the same policy; a failed nominal view receives no valid human-fit score.',
        behavior='All five original nonworsechoice guards and unchanged fullownTRAIN200HHmargins. Equal original support. Report every probe and no winner selection; any qualified probe still needs grouped ownTRAIN selection/independent confirmation and matched simple/OFF controls.',
        rationale='289/405 protecteddecisions occur at firstpermittedclock,78inputwinner changes later. Delaying may also worsen hardcommitment; isolate gate,dwell,margin,threshold before more intrinsic grids.',
        source_sha256={p:sha(ROOT/p) for p in ('tools/probe_protected_cached_readouts.py',
            'tools/review_protected_cached_readouts.py','behavioral/research/case_locked_readout.py',
            'behavioral/research/gated_sustained_readout.py','behavioral/research/sustained_readout.py','decision/readout.py')},
        new_neural_paths=0,new_fits=0,held_outcomes_read=False,goal_complete=False)
    write_json(REG,result);return result


def load_inputs():
    reg=read(REG)
    for p,h in reg['source_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Prospective readout source changed: '+p)
    jobs=bound(reg['jobs_manifest']);state=bound(reg['terminal_state']);bound(reg['inventory']);bound(reg['verified_bank'])
    job=jobs['jobs'][0];run=Path(reg['terminal_state']['path']).parent
    inv=WindowsArtifactInventory(reg['inventory']['path'],job,state['jobs'][job['job']],run)
    if inv.unavailable or not inv.value['backup_complete']:raise ValueError('Complete exact native artifact backup required')
    _,scope,protocol,fold,_,pilot,rows,_=inputs(reg['choice_bank']['path'])
    if scope['actual_output_head_sha256']!='9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591':raise ValueError('Exact protected head required')
    ref=job['kernel_slug']
    for r in rows['reference']:
        if r['physical_native_path']['ref']!=ref:raise ValueError('Foreign native path')
    return reg,inv,job,scope,protocol,fold,pilot,rows['reference']


def decoded_row(old,decoded,slot,policy):
    row=dict(old);choice=int(decoded['choice'][slot])
    number=lambda key:float(decoded[key][slot]) if np.isfinite(decoded[key][slot]) else None
    latency=number('neural_latency_ms')
    row.update(choice=choice,tie=bool(decoded['tie'][slot]),timeout=bool(decoded['timeout'][slot]),
        L_s=None if latency is None else latency/1000.,gap_hz=number('confidence_rate_gap_hz'),
        threshold_hz=policy['threshold_hz'],readout_gate_fraction=policy['gate_fraction'],**row_metadata(policy))
    return row


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every readout probe')
    cpu,tick=time.process_time(),time.monotonic();reg,inv,job,scope,protocol,fold,pilot,rows=load_inputs()
    grouped=defaultdict(list)
    for r in rows:grouped[r['batch']].append(r)
    controls={b['index']:b for b in job['native_plan']['batches'] if b['setting']['id']=='incumbent-K3-source0-baseline' and b['phase'] in ('background_control','rotating_control')}
    if len(controls)!=2:raise ValueError('Matched original protected nominal controls required')
    output.mkdir(parents=True);views={p:[] for p in reg['policies']};nominal={p:dict(background=[],preferred=[]) for p in reg['policies']}
    for batch in sorted(set(grouped)|set(controls)):
        prefix=f'human_outputs/batches/batch_{batch:04d}/';meta=inv.json(prefix+'batch.json')
        inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:counts=z['pool_counts'];clock=z['time_ms']
        if counts.shape!=(20,3,30000) or not np.allclose(clock,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError('Actual original full circuit geometry/clock changed')
        rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
        for name,policy in reg['policies'].items():
            decoded=apply_policy(rates,clock,policy,window_ms=1000.)
            if batch in controls:
                for slot,item in enumerate(meta['items']):
                    if item is None:continue
                    q=dict(choice=int(decoded['choice'][slot]),tie=bool(decoded['tie'][slot]),timeout=bool(decoded['timeout'][slot]))
                    if meta['phase']=='background_control':nominal[name]['background'].append(q)
                    elif item['control']=='preferred':nominal[name]['preferred'].append(dict(q,control='preferred',preferred=item['preferred']))
            else:
                for old in grouped[batch]:
                    slot=old['slot'];item=meta['items'][slot]
                    if any(item[n]!=old[n] for n in ('index','repeat','source_id','label','noise_level')):raise ValueError('Source/noise/slot identity changed')
                    row=decoded_row(old,decoded,slot,policy)
                    if name=='reference':
                        for key in ('choice','tie','timeout','L_s','gap_hz'):
                            if isinstance(old[key],float):
                                if row[key] is None or abs(row[key]-old[key])>1e-10:raise ValueError('Protected original endpoint not reproduced')
                            elif row[key]!=old[key]:raise ValueError('Protected original categories changed')
                    views[name].append(row)
        print(json.dumps(dict(stage='cached_native_causal_redecode',completed_batch=batch,total_physical_batches=len(grouped)+2)),flush=True)
    target=make_target(pilot,3,norms=fold['norms']);entries={}
    for name,rr in views.items():
        bg=nominal[name]['background'];preferred=nominal[name]['preferred']
        pref=preferred_response(preferred,[r['choice'] for r in preferred],3)
        eligible=len(bg)==20 and sum(r['choice']>=0 or r['tie'] for r in bg)<=1 and pref['eligible']
        endpoint=output/(name+'_endpoints.jsonl')
        endpoint.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rr),encoding='utf-8')
        m=make_native(rr,3).matrix
        entries[name]=dict(policy=reg['policies'][name],actual_paths=len(rr),new_neural_paths=0,
            background_crossings=sum(r['choice']>=0 or r['tie'] for r in bg),preferred_control=pref,nominal_eligible=bool(eligible),
            endpoint=bind(endpoint),metrics=metrics(target.matrix,m,3) if eligible else None,
            choice_loss=objective(target.matrix,m,3,fold['human_human_margins']) if eligible else None)
    if not entries['reference']['nominal_eligible']:raise ValueError('Protected reference control changed')
    for name,entry in entries.items():
        entry['choice_readiness']=readiness(entry['metrics'],entries['reference']['metrics'],True) if entry['nominal_eligible'] else None
    result=dict(schema='exact_protected_cached_readout_sensitivity_v30',status='decoded_TRAIN_sensitivity_independent_review_pending',
        registration=bind(REG),views=entries,original_ownTRAIN_signature=fold['train_signature'],pilot_human_rows=len(pilot),
        original_human_human_margins=fold['human_human_margins'],new_neural_paths=0,new_observer_fits=0,
        model_selected=False,held_outcomes_read=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else run(a.output);print(json.dumps(dict(status=r['status'])))
