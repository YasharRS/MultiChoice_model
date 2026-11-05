"""Independent paired a1/a1.5 R3 union and source0 TRAIN choices only.

Reuse each exact R0 once. Missing repetitions1/2 are actual native paths, not
observer samples. The reference is exactly originalR10 repeats0/1/2; no report
observer is refit and no held human outcome enters this confirmation.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import read,bind,bound,sha,choice_gate
from behavioral.research.incumbent_repeat_compare_contract import BANK_SCHEMA,SOURCE_CONTRACT
from behavioral.research.incumbent_repeat_compare_plan import load_capsule,reconstruct_plan
from behavioral.research.incumbent_repeat_compare_validation import validate_rows
from behavioral.research.population_gain_fit import metrics,GUARDS
from behavioral.pilot.observation import make_native
from tools.assemble_incumbent_repeat_confirmation import validate_union,read_endpoints
from tools.review_K4_reference_repeat_equivalence import verify_reference
from tools.review_incumbent_repeat_compare_nominal import verify_prior_nominal,SCHEMA
from tools.kaggle_parallel_vision import write_json
REQUIRED_SOURCES=tuple(dict.fromkeys((*SOURCE_CONTRACT,
    'tools/assemble_incumbent_repeat_compare.py','tools/assemble_incumbent_repeat_confirmation.py',
    'tools/review_K4_reference_repeat_equivalence.py','tools/collect_current_noisy_r10.py',
    'behavioral/research/current_repeat_validation.py','tools/score_class_shared_coupling.py',
    'behavioral/research/class_shared_coupling_objective.py','tools/score_goal33_native_point.py',
    'behavioral/research/population_gain_fit.py','behavioral/pilot/observation.py')))


def require(value,message):
    if not value:raise ValueError(message)


def anchors_pass(proof):
    for name in ('fixed_parent_anchor','current_input_anchor','variance_input_anchor'):
        p=proof[name]
        require(p['status']=='verified' and p['checks']['passed'] and p['checks']['checks']
            and all(p['checks']['checks'].values()) and p['technical_anchor_not_a_scored_new_trial'] is True,
            'Missing or failed original/currenta1/currenta1.5 actual native replay')
    require(proof['parallel']['status']=='verified' and proof['old_anchor']['status']=='verified',
        'Both concurrent devices/CPU/old native gates required')


def paired_unions(originals,additional,reference,settings):
    require(set(originals)==set(additional)==set(settings)=={'a1','a1p5'},'Exactly the two frozen conditions required')
    unions={};proofs={};physical=set();streams={}
    for condition in ('a1','a1p5'):
        rows,proof=validate_union(originals[condition],additional[condition],reference,settings[condition])
        local={}
        for row in rows:
            p=row['physical_native_path'];path=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            require(path not in physical,'One physical trajectory was relabelled as both conditions')
            physical.add(path);local[row['index'],row['repeat']]=p['seed'],p['slot']
        streams[condition]=local;unions[condition]=rows;proofs[condition]=proof
    require(streams['a1']==streams['a1p5'],'Competing conditions must retain paired image/repeat/random streams')
    require(len(physical)==4320,'Exactly4320 distinct actual native paths required')
    return unions,dict(status='verified',conditions=proofs,actual_native_paths=4320,
        reused_R0_paths=1440,new_R1_R2_paths=2880,paths_per_condition=2160,
        native_repeats_per_image_per_condition=3,paired_case_streams=True,
        distinct_seed_slot_clusters=len(set(streams['a1'].values())),
        stream_correlation='Different images reuse(seed,slot); conditions are intentionally paired. Preserve clustering.',
        final_R10_confirmation=False,technical_replays_count_as_extra_repeats=False)


def assemble(registration,bank_path,output):
    output=Path(output).resolve();require(not output.exists(),'Preserve each independent paired R3 review')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);bank=read(bank_path)
    require(reg['schema']==SCHEMA and reg['task']=='4class' and reg['context']=='source_0'
        and reg['repeats']==[1,2] and reg['amplitudes']==[1.,1.5]
        and reg['observer_fitting'] is False and reg['held_human_outcomes_used'] is False,
        'Prospectively registered choice-only paired confirmation required')
    require(set(REQUIRED_SOURCES).issubset(reg['source_sha256']),'Complete comparative/choice/provenance sources must be bound')
    for name,digest in reg['source_sha256'].items():require(sha(ROOT/name)==digest,'Registered source changed: '+name)
    require(bank['schema']==BANK_SCHEMA and bank['status']=='verified' and len(bank['jobs'])==2
        and len(bank['candidates'])==4 and bank['native_data_paths']==2880,'Full two-job two-condition native bank required')
    design=bound(bank['design']);manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state'])
    require(design['registration']==bind(registration) and manifest['native_measurement_design']==bank['design']
        and manifest['run_id']==terminal['run_id'],'New paired native run ownership differs')
    require(bank['collector_source_sha256']=={n:reg['source_sha256'][n] for n in SOURCE_CONTRACT},
        'Independent comparative native source contract differs')
    costs_binding=bind(reg['native_costs_to_bind_at_collect']);costs=bound(costs_binding)
    require(costs['status']=='native_bank_verified' and costs['verified_bank']==bind(bank_path)
        and costs['jobs_manifest']==bank['jobs_manifest'] and costs['terminal_state']==bank['terminal_state']
        and costs['all_prior_charges_retained'] is True,'Completed additive native cost receipt required')
    parent=bound(reg['parent_measurement']);variance=bound(reg['variance_parent_measurement'])
    require(parent['status']=='valid' and parent['task']=='4class' and parent['context']=='source_0'
        and parent['held_human_outcomes_read'] is False,'Exact original t5 parent required')
    reference_equivalence=verify_reference(reg['reference_R10_bank'],parent['registration'])
    from tools.score_class_shared_coupling import prepare
    data=prepare(parent['registration']['path'],parent['native_bank']['path'],parent['reference_bank']['path'],
        '4class',parent['parameter_key'])
    require(data['gate']['eligible'] and data['models']==parent['choice_metrics'],'Original t5 TRAIN qualification changed')
    a1bank=bound(parent['native_bank']);a1entry=next(e for e in a1bank['candidates'] if
        e['task']=='4class' and e['parameter_key']==parent['parameter_key'])
    vbank=bound(reg['variance_native_bank']);ventry=next(e for e in vbank['candidates'] if
        e['task']=='4class' and e['parameter_key']==variance['parameter_key'])
    settings=dict(a1=a1entry['candidate'],a1p5=ventry['candidate'])
    require(dict(settings['a1p5']['circuit'],sensory_event_scale=1.)==settings['a1']['circuit']
        and settings['a1p5']['mapping_sha256']==settings['a1']['mapping_sha256'],
        'Only declared mean-matched event variance may differ between cases')
    nominal=verify_prior_nominal(reg,expected_setting=settings['a1p5'],policy=data['reg']['readout_policies']['4class'])
    saved_nominal=bound(bank['prior_a1p5_nominal_controls'])
    for key in ('schema','status','variance_parent_measurement','source_bank','independent_variance_review','source_ref',
                'source_version','inventory','candidate','decision_readout','background_crossings','preferred_control',
                'controls','reused_control_paths','new_native_paths','new_independent_controls'):
        require(saved_nominal[key]==nominal[key],'Collector reused nominal proof differs from independent raw replay')
    originals={c:read_endpoints(dict(path=e['endpoint_path'],sha256=e['endpoint_sha256']))
        for c,e in (('a1',a1entry),('a1p5',ventry))}
    r10=bound(reg['reference_R10_bank']);refentry=next(e for e in r10['jobs'] if e['task']=='4class')
    reference=[r for r in read_endpoints(dict(path=refentry['endpoint_path'],sha256=refentry['endpoint_sha256']))
        if r['repeat'] in (0,1,2)]
    jobs={j['job']:j for j in manifest['jobs']};proofs={p['job']:p for p in bank['jobs']}
    require(len(jobs)==len(proofs)==2 and set(jobs)==set(proofs)==set(design['jobs']),
        'Two distinct jobs and independent native proofs required')
    additional={c:{} for c in settings};eligibilities={c:[] for c in settings}
    for jobname,job in jobs.items():
        proof=proofs[jobname];saved=terminal['jobs'][jobname];repeat=job['native_plan']['additional_repeat']
        require(repeat in (1,2) and proof['status']=='verified' and saved['status']=='COMPLETE'
            and saved['version_number']==1 and saved['ref']==job['kernel_slug']
            and job['incumbent_repeat_compare_design']==design['jobs'][jobname],'Exact registered repeat ownership differs')
        anchors_pass(proof);inv=bound(proof['inventory'])
        require(inv['backup_complete'] and inv['ref']==job['kernel_slug'] and inv['version_number']==1
            and all(f['backup_status'] in ('downloaded','verified') for f in inv['files']),'Preserve all new published artifacts first')
        capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],
            '4class',job['expected_checkpoint_sha256']['4class']);plan=reconstruct_plan(job,capsule)
        require(plan['candidates']==[settings['a1'],settings['a1p5']] and job['decision_readout']==nominal['decision_readout'],
            'Frozen paired model/readout identity differs across repetitions')
        selected=[e for e in bank['candidates'] if e['job']==jobname]
        require(len(selected)==2 and {e['condition'] for e in selected}==set(settings),'One candidate entry per case/job required')
        allrows=[]
        for entry in selected:
            c=entry['condition'];require(entry['candidate']==settings[c] and entry['registered_additional_repeat']==repeat
                and entry['native_paths']==720 and repeat not in additional[c], 'Foreign/duplicate case or repeat')
            rows=read_endpoints(dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']))
            require(len(rows)==720 and {r['candidate'] for r in rows}=={settings[c]['id']},'Wrong actual case endpoints')
            additional[c][repeat]=rows;eligibilities[c].append(entry['readout_eligible']);allrows.extend(rows)
            if c=='a1p5':
                provenance=entry['nominal_control_provenance']
                require(provenance['proof']==bank['prior_a1p5_nominal_controls']
                    and provenance['new_independent_controls']==0 and provenance['reused_control_paths']==40,
                    'Reused a1.5 controls cannot become extra independent observations')
        validate_rows(allrows,plan,job['decision_readout'])
    unions,unionproof=paired_unions(originals,additional,reference,settings)
    sources=set(data['fold']['train_ids']);ownref=[r for r in reference if r['source_id'] in sources]
    require(len(data['train'])==11200 and len(ownref)==1680,'Original11200ownTRAIN observations and1680reference paths required')
    refmetrics=metrics(data['target'].matrix,make_native(ownref,4).matrix,4)
    records={};own={}
    for c in ('a1','a1p5'):
        own[c]=[r for r in unions[c] if r['source_id'] in sources]
        require(len(own[c])==1680,'Each case needs every source0ownTRAIN path acrossR3')
        m=metrics(data['target'].matrix,make_native(own[c],4).matrix,4)
        controls=all(eligibilities[c]) and (a1entry if c=='a1' else ventry)['readout_eligible'] and refentry['readout_eligible']
        records[c]=dict(choice_metrics=m,original_reference_choice_gate=choice_gate(m,refmetrics,controls),
            per_repeat={str(r):metrics(data['target'].matrix,make_native([v for v in own[c] if v['repeat']==r],4).matrix,4)
                for r in range(3)},ownTRAIN_paths=1680)
    records['a1p5']['candidate_minus_a1_choice_deltas']={n:records['a1p5']['choice_metrics'][n]-records['a1']['choice_metrics'][n]-1e-12 for n in GUARDS}
    records['a1p5']['nonworse_than_a1_all_five']=all(v<=0 for v in records['a1p5']['candidate_minus_a1_choice_deltas'].values())
    output.mkdir(parents=True);endpoints={}
    for c,rows in unions.items():
        path=output/(c+'_actual_R3_endpoints.jsonl')
        with path.open('x',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        endpoints[c]=bind(path)
    result=dict(schema='independent_K4t5_paired_a1_a1p5_R3_choice_confirmation_v34',status='verified',
        registration=bind(registration),native_bank=bind(bank_path),costs=costs_binding,union=unionproof,union_endpoints=endpoints,
        parent_measurement=reg['parent_measurement'],variance_parent_measurement=reg['variance_parent_measurement'],
        reference_R10_bank=reg['reference_R10_bank'],full720_reference_R10_R1_correspondence=reference_equivalence,
        prior_nominal_reuse=nominal,original_human_TRAIN_rows=11200,original_TRAIN_signature=data['fold']['train_signature'],
        reference_R3_metrics=refmetrics,reference_R3_per_repeat={str(r):metrics(data['target'].matrix,
            make_native([v for v in ownref if v['repeat']==r],4).matrix,4) for r in range(3)},conditions=records,
        original_HH_margins_unchanged=data['fold']['human_human_margins'],new_observer_fits=0,
        held_human_outcomes_read=False,conditional_adaptive_internal_confirmation=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        scope='Choice-only paired R3; no newDT/RT/confidence/J or finalR10 acceptance claim',
        best_promoted=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','bank','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=assemble(a.registration,a.bank,a.output)
    print(json.dumps(dict(status=r['status'],conditions={c:v['original_reference_choice_gate'] for c,v in r['conditions'].items()})))
