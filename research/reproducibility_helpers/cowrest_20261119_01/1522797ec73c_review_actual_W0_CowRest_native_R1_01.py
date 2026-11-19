"""Preregistered complete raw and independently computed human/scalar review."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,math,time
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def run(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    life=module(reg['lifecycle']['path'],'_frozen_W0_CowRest_lifecycle')
    final=Path(reg['finalizer_output']);runtime=read(final/'runtime.json')
    assert runtime['status']=='native_R1_bank_verified_pending_independent_review' and not life.pid_alive(runtime['pid'])
    complete=read(final/'completion_record.json')
    for stage in complete['stages']:assert stage['exit_code']==stage['launcher_exit_code']==stage['worker_exit_code']==0 and stage['launcher_confirmed_exited'] and stage['worker_confirmed_exited']
    scalar=module(reg['scalar_helper']['path'],'_original_W0_stdlib_scalar')
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        from tools import collect_shared_W0_CowRest_wang as collector
        bank=checked(complete['native_bank']);assert bank['schema']==collector.BANK_SCHEMA
        assert bank['deployment']==reg['submitted_deployment'] and bank['task']=='4class'
        d=Path(bank['deployment']['path']);ctx=collector.intake(reg['approved_repo'],d)
        assert ctx['remote']['ref']==reg['exact_ref'] and ctx['remote']['version']==1
        archive,inventory_pin=ctx['audit'].complete_inventory(bank['inventory']['path'],d.parent,ctx['remote'])
        count,lenbytes=0,0
        for item in checked(bank['inventory'])['files']:
            path=archive.verified[item['name']];value=pin(path);assert value['sha256']==item['sha256'] and value['bytes']==item['size_bytes'];count+=1;lenbytes+=value['bytes']
        target=checked(bank['target']);scalar.human_rebuild(target)
        results={};scores={};seconds=[];proof_counts=dict(DATA=0,control=0)
        for record in bank['records']:
            role=record['role'];assert role not in results and record['repeat_ids']==[0]
            value=collector.decode_role(ctx,archive,role);rows=checked(record['endpoints']);assert rows==value['rows'] and len(rows)==720
            assert value['physical_trial_identity']==record['physical_trial_identity']
            assert record['effective_DATA_head_file_sha256']==ctx['request']['input_identity']['candidate_head' if role=='candidate' else 'base_head']
            scores[role]=scalar.manual_score(target,rows,.40484409904298024);scalar.compare_score(scores[role],checked(record['score']))
            for name in value['proof_names']:
                p=read(archive.verified[name]);assert math.isfinite(p['native_start']) and math.isfinite(p['native_end']) and p['native_end']>=p['native_start']
                seconds.append(p['native_end']-p['native_start']);proof_counts['control' if '/control-' in name else 'DATA']+=1
            results[role]=value
        assert set(results)=={'reference','candidate'} and proof_counts==dict(DATA=72,control=4)
        oldrows,_=collector.reference_rows(ctx);assert oldrows==results['reference']['rows']
        replay=collector.replay_reference_arrays(ctx,archive,results['reference']);assert replay['array_comparisons']==468
        cost=checked(bank['cost_ledger']);assert abs(math.fsum(seconds)-cost['native_device_seconds'])<1e-8
        assert cost['authoritative_job_wall_seconds'] is None and not cost['synthetic'] and not cost['fantasy']
        deltas={key:scores['candidate']['metrics'][key]-scores['reference']['metrics'][key] for key in collector.GUARDS}
        for key,value in deltas.items():scalar.close(value,bank['five_guard_deltas'][key])
        j0,j1=(scores[r]['J'] for r in ['reference','candidate'])
        result=dict(schema='independent_actual_W0_CowRest_shared_head_R1_review_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(registration),completion_record=pin(final/'completion_record.json'),verified_bank=complete['native_bank'],
            exact_ref=reg['exact_ref'],version=1,files_rehashed=count,inventory_bytes=lenbytes,
            human_target_independently_rebuilt=True,human_rows=14324,people=20,images_per_role=720,DATA_paths=1440,repeats=[0],
            full_actual_raw_auditor_replayed=True,independent_stdlib_scores=scores,reference_array_replay=replay,proof_counts=proof_counts,
            J_reduction_percent=(1-j1/j0)*100.,five_guard_deltas=deltas,all_five_point_guards_nonworse=all(x<=1e-12 for x in deltas.values()),
            both_HH_components_within_bounds=scores['candidate']['metrics']['accuracy_mae']<=.06138055280236431 and scores['candidate']['metrics']['DT_mean_mae_s']<=.10453799040460847,
            raw_Wang_choices_and_fixed_DT_offset=True,neural_SEM_not_estimated_or_borrowed_from_R1=True,
            R1_J_improvement_merits_real_paired_R3=bool(j1<j0-1e-12),final_R10_qualification=False,
            native_device_seconds=math.fsum(seconds),cost_ledger=bank['cost_ledger'],confidence_not_fitted_or_scored=True,
            same_cohort_adaptive_internal_reconstruction_only=True,
            CPU_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,final_identity_locked=False)
    out=Path(reg['output']);out.mkdir(exist_ok=False)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),J_reduction_percent=result['J_reduction_percent'],accepted=False)))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
