"""Register/prepare full frozen K3 R3 coverage; never upload, submit or fit."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha
from tools.kaggle_parallel_vision import write_json
from tools.fit_pooled_observation import read_native
from tools.review_drive_time_native_choices import bound, binding
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule
from behavioral.research.native_coverage_plan import make_plan, CONTEXTS, DATA_PHASE, NATIVE_SEED

LOCAL = ROOT.parent / 'work/pooled_human_fit_20261101'
DESIGN = ROOT / 'research/NATIVE_COVERAGE_K3_R3_DESIGN_20261103.json'


def register():
    if DESIGN.exists(): raise FileExistsError('Preserve original registration')
    seal = ROOT / 'research/NATIVE_PRECISION_R3_REVIEW_20261103.json'
    review = read(seal)
    if review['status'] != 'verified_K3_larger_TRAIN_supported_K4_negative_preserved':
        raise ValueError('Independent R3 evidence required first')
    prior = read(ROOT / 'research/NATIVE_PRECISION_R3_DESIGN_20261103.json')
    result = dict(schema='registered_frozen_K3_full_native_R3_coverage_v1',
        registered_at=datetime.now(timezone.utc).isoformat(), prior_R3_review=binding(seal),
        reference_bank=prior['reference_bank'], matched_gain_bank=prior['matched_gain_bank'],
        precision_bank=binding(Path(read(LOCAL/'native_precision_build_pointer_01.json')['state']).parent/'verified_01/comparison.json'),
        capsule_preparation=prior['capsule_preparation'], connector_TRAIN_review=prior['connector_TRAIN_review'],
        family_by_task={'3class':'drive_time'}, transported_contexts={'3class':9}, contexts=CONTEXTS,
        allocation=[dict(account=a,profile='personal' if a=='yasharrshahir' else a,
            task='3class',shard_index=i,shard_count=6) for i,a in enumerate(
                ('yasharrs','yshahir','aahm18766','barekati77','yasharrshahir','ibrainbytes'))],
        rationale='K3 mean-matched fixed family passed all5 prospective R3 pilot contexts. Full R3 preserves precision before original full source-block gates; no new parameter point.',
        repetitions=[0,1,2], total_full_R3_model_paths=14580, cached_paths_reused=855,
        planned_new_native_paths=13725,
        cached_scope='Nine existing R0 pilots405paths; five source-context R1/R2 precision extensions450paths. Verify every cached byte/physical stream; none resimulated.',
        physical_model='Full2000neurons,20independentreplicas/device,two distinct T4s,dt.1ms,Euler,float64,frozenNMDA/delay/refractory.',
        fixed_input='Exact existing context TRAIN mean-matched gain,static visualTRAINq95,input50-1050ms,sim3000ms; no class/noise/image normalization.',
        fixed_readout='Existing20Hz,50mscausal,50msdwell,gate.25; zero margin.',
        TRAIN_qualification='Original full five-source-block stability and choice/accuracy/recall/unique gates per ownTRAIN context; no failed context dropped or threshold relaxed.',
        fallback='Reference for invalid subject3 and each unqualified context. Foldheads are a pipeline, not one final identity. Never choose best head from held scores.',
        outcome_scope='All540 image evidence transported per head for reusable coverage. No held human responses may be read/scored until original TRAIN gates and matched observer selection/calibration freeze.',
        behavior_comparison='Use actual paired reference repeats0/1/2, same original protocol/margins/noimage; noR10average or simulated outcome substituted.',
        K4_scope='No K4 native job promoted. Diagnose TRAIN-only transfer from evidence using saved results separately.',
        prior_GPU_costs=review['account_costs'], prior_local_ledger=review['independent_metrics'],
        all_prior_costs_retained=True, recurring_scheduler_status='PAUSED',
        sources={n:sha(ROOT/n) for n in ('tools/prepare_native_coverage.py','behavioral/research/native_coverage_plan.py')},
        tests=binding(LOCAL/'native_coverage_plan_tests_01.xml'),
        new_fits=0,new_native_paths=0,raw_human_upload=False,held_human_outcomes_read=False,
        human_fit_accepted=False,final_identity_selected=False,final_R10_confirmation=False,goal_complete=False)
    write_json(DESIGN,result); return result


def prepare(output):
    output=Path(output).resolve(); tick,cpu=time.monotonic(),time.process_time()
    if output.exists(): raise FileExistsError('Preserve every preparation')
    design=read(DESIGN)
    for n,digest in design['sources'].items():
        if sha(ROOT/n)!=digest: raise ValueError('Registered preparation source changed')
    prepared=bound(design['capsule_preparation']); spec=prepared['tasks']['3class']
    manifest=spec['capsule_manifest']; m=bound(manifest)
    cap=DriveTimeEvidenceCapsule(Path(manifest['path']).parent,manifest['sha256'],'3class',m['identity']['checkpoint_sha256'])
    if len(cap.samples['test_noisy'])!=540 or sorted(cap.human_contexts)!=sorted(CONTEXTS):
        raise ValueError('Exact original540stimuli/nine frozen heads required')
    reference=bound(design['reference_bank']); entry=next(j for j in reference['jobs'] if j['task']=='3class')
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256'] or not entry['readout_eligible']: raise ValueError('Actual full native reference changed')
    refs={(r['index'],r['repeat']):r for r in read_native(entry['endpoint_path']) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)}
    if len(refs)!=1620: raise ValueError('Full actual reference R3 required')
    matched={c['context']:c for c in bound(design['matched_gain_bank'])['candidates'] if c['task']=='3class'}
    precision={(c['context'],c['reference_repeat']):c for c in bound(design['precision_bank'])['candidates']
        if c['task']=='3class' and c['gain_rule']=='mean_matched'}
    gains={n:spec['contexts'][n]['matched_task_gain'] for n in CONTEXTS}
    cached={}; cached_physical=set()
    for name in CONTEXTS:
        old=[matched[name]]+[precision[name,r] for r in (1,2) if name.startswith('source_')]
        cached[name]={}
        for source in old:
            if sha(source['endpoint_path'])!=source['endpoint_sha256'] or not source['readout_eligible']: raise ValueError('Cached head data changed/invalid')
            for row in read_native(source['endpoint_path']):
                key=row['index'],row['repeat']; ref=refs[key]
                if key in cached[name] or any(row[k]!=ref[k] for k in ('source_id','label','noise_level','split','repeat','slot','native_seed')):
                    raise ValueError('Cached native identity/paired stream differs')
                expected=dict(entry['locked_candidate'],gain=gains[name],evidence_case=name,mapping_sha256=cap.cases[name]['mapping_sha256'])
                if {k:v for k,v in row['setting'].items() if k!='id'}!={k:v for k,v in expected.items() if k!='id'}: raise ValueError('Cached Wang/head/gain changed')
                physical=tuple(row['physical_native_path'][k] for k in ('ref','version','batch','slot','seed'))
                if physical in cached_physical: raise ValueError('Cached physical data duplicated')
                cached_physical.add(physical); cached[name][key]=row
    if len(cached_physical)!=855: raise ValueError('All855cached paths must exist exactly')
    output.mkdir(); records=[]; seen=set(); cache_keys={(n,*k) for n,d in cached.items() for k in d}
    for allocation in design['allocation']:
        plan=make_plan(cap,entry['locked_candidate'],CONTEXTS,gains,shard_index=allocation['shard_index'])
        for name in CONTEXTS:
            if {tuple(k) for k in plan['coverage']['cached_path_keys_by_context'][name]}!=set(cached[name]): raise ValueError('Cached exclusion differs')
        for b in plan['batches'][3:]:
            if b['phase']!=DATA_PHASE: raise ValueError('New control is not a data path')
            name=b['setting']['evidence_case']
            for slot,item in enumerate(b['items']):
                if item is None: continue
                key=(name,item['index'],item['repeat']); ref=refs[item['index'],item['repeat']]
                if key in seen or key in cache_keys or slot!=ref['slot'] or ref['native_seed']!=NATIVE_SEED or any(item[k]!=ref[k] for k in ('source_id','label','noise_level','split','repeat')): raise ValueError('New path duplicated/unpaired')
                seen.add(key)
        path=output/(allocation['account']+'_plan.json'); write_json(path,plan)
        records.append(dict(allocation,plan=binding(path),canonical_batches=len(plan['batches']),native_data_paths=plan['coverage']['native_data_paths']))
    expected={(n,i,r) for n in CONTEXTS for i in range(540) for r in (0,1,2)}
    if len(seen)!=13725 or seen&cache_keys or seen|cache_keys!=expected: raise ValueError('Full exact native R3 union incomplete')
    result=dict(schema='frozen_K3_full_native_R3_preparation_v1',status='verified_not_packaged_not_submitted',
        created_at=datetime.now(timezone.utc).isoformat(),design=binding(DESIGN),plans=records,
        tasks={'3class':dict(capsule_manifest=manifest,transported_contexts=CONTEXTS,executed_contexts=CONTEXTS)},
        full_native_reference=binding(entry['endpoint_path']),cached_paths_verified=855,
        planned_new_native_paths=len(seen),combined_R3_paths=14580,
        original_physical_seed_slots_and_parameters_unchanged=True,all_shards_disjoint=True,
        ownTRAIN_and_held_human_outcomes_read=False,new_fits=0,new_native_paths=0,
        source_packaging_and_CUDA_quota_storage_preflight_pending=True,
        prior_ledger=design['prior_local_ledger'],all_prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,final_R10_confirmation=False,goal_complete=False)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();r=register() if a.register else prepare(a.output)
    print({k:r[k] for k in ('schema','status','planned_new_native_paths','combined_R3_paths') if k in r})
