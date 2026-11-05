"""Verify K4t5 R0+newR1/R2 union and compare ownTRAIN choices only.

No observer calibration, held human scoring, native simulation or R10 claim.
Original ownTRAIN target/guard definitions and full native path identities stay
explicit; cached reference uses exactly the same three physical streams.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import read,bind,bound,sha,choice_gate
from behavioral.research.incumbent_repeat_contract import BANK_SCHEMA,SOURCE_CONTRACT
from behavioral.research.incumbent_repeat_plan import reconstruct_plan,load_capsule
from behavioral.research.incumbent_repeat_validation import validate_rows
from behavioral.research.population_gain_fit import metrics
from behavioral.pilot.observation import make_native
from tools.kaggle_parallel_vision import write_json
from tools.review_K4_reference_repeat_equivalence import verify_reference
REQUIRED_SOURCES=tuple(dict.fromkeys((*SOURCE_CONTRACT,
    'tools/assemble_incumbent_repeat_confirmation.py','tools/score_class_shared_coupling.py',
    'behavioral/research/class_shared_coupling_objective.py','behavioral/research/goal32_native_objective.py',
    'tools/score_goal33_native_point.py','behavioral/research/population_gain_fit.py',
    'behavioral/pilot/observation.py','tools/review_K4_reference_repeat_equivalence.py',
    'tools/collect_current_noisy_r10.py','behavioral/research/current_repeat_validation.py',
    'bridge/frozen_case_capsule.py','decision/synaptic_precision.py')))


def require(value,message):
    if not value:raise ValueError(message)


def read_endpoints(spec):
    require(bind(spec['path'])==spec,'Endpoint bytes changed')
    return [json.loads(line) for line in Path(spec['path']).read_text(encoding='utf-8').splitlines()]


def validate_union(original,additional,reference,setting,n=720):
    require(len(original)==n and {r['repeat'] for r in original}=={0}
        and set(additional)=={1,2},'Reused R0 and ONLY missing R1/R2 required')
    refs={(r['index'],r['repeat']):r for r in reference}
    require(len(reference)==len(refs)==3*n and set(refs)=={(i,r) for i in range(n) for r in range(3)},
        'Matched cached reference must be exactlyR3, never allR10 or justR1')
    rows=[*original,*additional[1],*additional[2]];seen=set();paths=set();streams=defaultdict(set)
    for row in rows:
        i,repeat=row['index'],row['repeat'];key=i,repeat;physical=row['physical_native_path']
        require(key in refs and key not in seen and row['setting']==setting,'Duplicate path or changed fixed model')
        ref=refs[key];slot=row['slot']
        require(all(row[n]==ref[n] for n in ('source_id','label','noise_level','index','repeat'))
            and slot==row['expected_slot']==physical['slot']==ref['slot']
            and row['native_seed']==physical['seed']==ref['native_seed']==2026110201
            and physical['version']==1 and physical['batch']==row['batch'],
            'Actual source/noise/label/seed/rotated slot differs from cached reference')
        path=tuple(physical[n] for n in ('ref','version','batch','slot','seed'));stream=physical['seed'],slot
        require(path not in paths and stream not in streams[i],'One actual path or same-image random stream counted twice')
        paths.add(path);streams[i].add(stream);seen.add(key)
    require(seen==set(refs) and all(len(v)==3 for v in streams.values()),'Incomplete distinct-stream R3 union')
    return rows,dict(status='verified',noisy_images=n,actual_native_paths=len(paths),native_repeats_per_image=3,
        full_presented_stimulus_coverage=True,final_R10_confirmation=False,
        original_R0_paths_reused=n,new_R1_R2_paths=2*n,technical_replays_are_extra_repetitions=False,
        stream_correlation='Different images reuse(seed,slot); do not treat all paths as independent observations.')


def assemble(registration,bank_path,output):
    output=Path(output).resolve();require(not output.exists(),'Preserve every independent R3 review')
    tick,cpu=time.monotonic(),time.process_time();reg=read(registration);bank=read(bank_path)
    require(reg['schema']=='goal34_registered_K4_t5_repeat_confirmation' and reg['task']=='4class'
        and reg['context']=='source_0' and reg['repeats']==[1,2] and reg['observer_fitting'] is False
        and reg['held_human_outcomes_used'] is False,'Prospectively registered fixed choice-only confirmation required')
    require(set(REQUIRED_SOURCES).issubset(reg['source_sha256']),'All source, provenance and choice paths must be registered')
    for name,digest in reg['source_sha256'].items():require(sha(ROOT/name)==digest,'Registered source changed: '+name)
    require(bank['schema']==BANK_SCHEMA and bank['status']=='verified' and len(bank['jobs'])==2,
        'Complete independently verified additional-repeat bank required')
    design=bound(bank['design']);manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state'])
    require(design['registration']==bind(registration) and manifest['native_measurement_design']==bank['design']
        and manifest['run_id']==terminal['run_id'],'Registered native run ownership differs')
    require(bank['collector_source_sha256']=={n:reg['source_sha256'][n] for n in SOURCE_CONTRACT},
        'Independent collector source contract differs')
    cost_binding=bind(reg['native_costs_to_bind_at_collect']);costs=bound(cost_binding)
    require(costs['status']=='native_bank_verified' and costs['verified_bank']==bind(bank_path)
        and costs['jobs_manifest']==bank['jobs_manifest'] and costs['terminal_state']==bank['terminal_state']
        and costs['all_prior_charges_retained'] is True,'Completed additive native cost ledger required')
    parent=bound(reg['parent_measurement'])
    require(parent['status']=='valid' and parent['schema']=='goal33_class_shared_actual_native_ownTRAIN_objective_v33'
        and parent['held_human_outcomes_read'] is False,'Exact qualified K4t5 required')
    reference_equivalence=verify_reference(reg['reference_R10_bank'],parent['registration'])
    from tools.score_class_shared_coupling import prepare
    data=prepare(parent['registration']['path'],parent['native_bank']['path'],parent['reference_bank']['path'],
        '4class',parent['parameter_key'])
    require(data['gate']['eligible'] and parent['choice_metrics']==data['models'],
        'Frozen original K4t5 ownTRAIN qualification changed')
    oldbank=bound(parent['native_bank']);oldentry=next(e for e in oldbank['candidates'] if
        e['task']=='4class' and e['parameter_key']==parent['parameter_key'])
    setting=oldentry['candidate'];original=read_endpoints(dict(path=oldentry['endpoint_path'],sha256=oldentry['endpoint_sha256']))
    r10=bound(reg['reference_R10_bank']);require(r10['schema']=='current_trained_full_noisy_R10_bank_v1'
        and r10['status']=='verified','Actual original reference R10 required')
    refentry=next(e for e in r10['jobs'] if e['task']=='4class')
    coverage=refentry['full_repeated_coverage']
    require(coverage['status']=='verified' and coverage['noisy_images']==720 and coverage['native_repeats_per_image']==10
        and coverage['final_R10_confirmation'] is True,'Unproven cached referenceR10')
    allref=read_endpoints(dict(path=refentry['endpoint_path'],sha256=refentry['endpoint_sha256']))
    require(len(allref)==7200 and len({(r['index'],r['repeat']) for r in allref})==7200,'Incomplete referenceR10')
    reference=[r for r in allref if r['repeat'] in (0,1,2)]
    jobs={j['job']:j for j in manifest['jobs']};proofs={p['job']:p for p in bank['jobs']};additional={};controls=[]
    require(set(jobs)==set(proofs)==set(design['jobs']),'Unique ownership proof required for every new job')
    for entry in bank['candidates']:
        job=jobs[entry['job']];proof=proofs[entry['job']];saved=terminal['jobs'][job['job']]
        repeat=entry['registered_additional_repeat']
        require(repeat in (1,2) and repeat not in additional and saved['status']=='COMPLETE'
            and saved['version_number']==1 and saved['ref']==job['kernel_slug'] and proof['status']=='verified'
            and job['incumbent_repeat_design']==design['jobs'][job['job']],'Additional repeat/version ownership differs')
        inv=bound(proof['inventory']);require(inv['backup_complete'] and inv['ref']==job['kernel_slug']
            and inv['version_number']==1 and all(f['backup_status'] in ('downloaded','verified') for f in inv['files']),
            'Every published new output must be preserved')
        for name in ('fixed_parent_anchor','current_input_anchor'):
            p=proof[name];require(p['status']=='verified' and p['checks']['passed']
                and all(p['checks']['checks'].values()),'Actual retained/current R0 anchor failed')
        require(proof['parallel']['status']=='verified' and proof['old_anchor']['status']=='verified',
            'Per-device independent native/CPU replay required')
        capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],
            '4class',job['expected_checkpoint_sha256']['4class'])
        plan=reconstruct_plan(job,capsule)
        require(plan['candidates']==[setting] and entry['candidate']==setting and plan['additional_repeat']==repeat
            and job['decision_readout']==refentry['decision_readout'],'Fixed model/readout changed across repetitions')
        rows=read_endpoints(dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']))
        validate_rows(rows,plan,job['decision_readout']);additional[repeat]=rows;controls.append(entry['readout_eligible'])
    rows,union=validate_union(original,additional,reference,setting)
    sources=set(data['fold']['train_ids']);own=[r for r in rows if r['source_id'] in sources]
    ownref=[r for r in reference if r['source_id'] in sources]
    require(len(own)==len(ownref)==1680 and len(data['train'])==11200,'All original source0 ownTRAIN rows required')
    model={name:metrics(data['target'].matrix,make_native(rr,4).matrix,4) for name,rr in (('candidate',own),('reference',ownref))}
    gate=choice_gate(model['candidate'],model['reference'],all(controls) and oldentry['readout_eligible'] and refentry['readout_eligible'])
    per_repeat={str(r):{name:metrics(data['target'].matrix,make_native([x for x in rr if x['repeat']==r],4).matrix,4)
        for name,rr in (('candidate',own),('reference',ownref))} for r in range(3)}
    output.mkdir(parents=True)
    endpoints=output/'K4t5_actual_R3_endpoints.jsonl'
    with endpoints.open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    result=dict(schema='independent_fixed_K4t5_paired_R3_choice_confirmation_v34',status='verified',
        registration=bind(registration),native_bank=bind(bank_path),parent_measurement=reg['parent_measurement'],
        cached_reference_R10=reg['reference_R10_bank'],union=union,union_endpoints=bind(endpoints),
        full720_reference_R10_R1_correspondence=reference_equivalence,
        ownTRAIN_native_paths_per_arm=1680,original_human_TRAIN_rows=11200,
        original_TRAIN_signature=data['fold']['train_signature'],metrics=model,choice_gate=gate,per_repeat=per_repeat,
        original_R1_metrics=parent['choice_metrics'],new_observer_fits=0,neural_replays_counted_as_new_repeats=False,
        held_human_outcomes_read=False,conditional_adaptive_internal_confirmation=True,
        original_costs=cost_binding,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,scope='Choice-only frozen t5 R3; no DT/RT/confidence improvement or finalR10 acceptance claim',
        best_promoted=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','bank','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=assemble(a.registration,a.bank,a.output);print(json.dumps(dict(status=r['status'],choice_gate=r['choice_gate'])))
