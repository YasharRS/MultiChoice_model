"""Strict full720 native collection for the declared W0 shared CowRest weights."""
import argparse,base64,hashlib,inspect,json,lzma,math,time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from tools import adaptive_filtered_wang_gpu as adaptive,filtered_wang_native as support
from tools import shared_W0_CowRest_wang_native as native,w0_sensory_variance_fixture as fixture
from tools import shared_W0_CowRest_input as inputs,review_shared_W0_CowRest_native as core
from tools.W0_CowRest_bootstrap_v2 import notebook_source
ROOT=Path(__file__).resolve().parents[1]
BANK_SCHEMA='shared_W0_CowRest_verified_native_bank_v1'
GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
PHYSICAL_ARRAYS={'pool_counts','time_ms','input_evidence','gain_hz','class_log_gains','class_multipliers','choice',
    'crossing_time_ms','neural_latency_ms','confidence_rate_gap_hz','tie','timeout','pre_stimulus_crossing'}
pin,read,checked,require,encoded,digest=(getattr(inputs,n) for n in ('pin','read','checked','require','encoded','digest'))
def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    return pin(path)
def replace(source,old,new):
    require(source.count(old)==1,'Approved parser boundary changed');return source.replace(old,new,1)
def uploaded_overlay(audit,sealed):
    require(pin(audit.__file__)['sha256']=='2a80f11558a87ae59e74517a69a91a6f9b795b7e716d55a9ff02452d46e624a5','Approved archive parser changed')
    source=inspect.getsource(audit.verified_uploaded_overlay)
    source=replace(source,'hashes["accuracy_dt_native_request.json"]','hashes["shared_W0_CowRest_connector_request.json"]')
    source=replace(source,'    compressed = "decompress(b64decode(payload, validate=True))" in "".join(code[0])',
        '    require("decompress(b85decode(payload))" in "".join(code[0]) and "from lzma import decompress" in "".join(code[0]), "Exact registered lossless codec required")\n    compressed = True')
    source=replace(source,'raw = b64decode(value, validate=True)','raw = b85decode(value)')
    ns=dict(vars(audit),b85decode=base64.b85decode,decompress=lzma.decompress)
    exec(compile(source,__file__+':lossless_exact_overlay','exec'),ns);return ns['verified_uploaded_overlay'](sealed)
def expected_overlay(base_repo,deploy,sealed,preparation,model):
    m=model['manifest'];lock=read(checked(m['pins']['reference_lock']));baseline=read(checked(lock['native_bank']));old=read(checked(baseline['requests']));preflight=read(checked(old['preflight']))
    result={name:(Path(base_repo)/name).read_bytes() for name in deploy.NATIVE_FILES}
    result['tools/final_wang_kaggle_gpu.py']=adaptive.telemetry_overlay(native.worker_overlay(result['tools/final_wang_kaggle_gpu.py'].decode())).encode()
    result['tools/staged_wang_native_runner.py']=native.staged_overlay(result['tools/staged_wang_native_runner.py'].decode()).encode()
    result['decision/sized_kinetic_validation.py']=fixture.overlay(result['decision/sized_kinetic_validation.py'].decode()).encode()
    for name in ['filtered_wang_native.py','adaptive_filtered_wang_hosted_entry.py','shared_W0_CowRest_wang_native.py','shared_W0_CowRest_wang_hosted_entry.py','w0_sensory_variance_fixture.py','fixed_half_head_timing_fixture.py']:
        result['tools/'+name]=(ROOT/'tools'/name).read_bytes()
    result['tools/accuracy_dt_wang_hosted_entry.py']=b'from tools.shared_W0_CowRest_wang_hosted_entry import run\n'
    result.update({'base_job.json':checked(preflight['files']['4class']['native_job']).read_bytes(),
        'paired_plan.json':checked(m['pins']['paired_plan']).read_bytes(),
        'candidate_evidence.npy':checked(m['payloads']['candidate_DATA_evidence']).read_bytes(),
        'candidate_head.npy':checked(m['payloads']['candidate_shared_head']).read_bytes(),
        native.REQUEST_FILE:encoded(sealed['request'])})
    result['adaptive_execution_binding.json']=encoded(dict(schema='shared_W0_CowRest_connector_progress_binding_v1',task='4class',
        ref=sealed['request']['ref'],version_number=1,cached_data_batches=0,total_data_batches=72,native_request_sha256=sealed['request_content_sha256']))
    return result
def verify_bootstrap(deploy,sealed,overlay,model):
    package,source=notebook_source(deploy,model['manifest']['pins']['original_capsule'],overlay,'4class',model['identity']['geometry'])
    book=read(checked(sealed['notebook']));cells=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
    require(cells==[source] and package==sealed['package_sha256'],'Full notebook/bootstrap/package changed')
def intake(base_repo,deployment,*,allow_prepared=False):
    deploy,audit=adaptive.modules(base_repo);sealed=read(deployment);preparation=read(Path(deployment).with_name('local_preparation.json'))
    request=native.validate_request(sealed['request']);model=inputs.load_export(checked(preparation['candidate_input']))
    require(sealed['task']=='4class' and sealed['phase']=='all' and sealed['parents']==[] and model['identity']==request['input_identity']
        and request['input_identity_sha256']==model['input_identity_sha256'] and request['paired_plan_sha256']==sealed['plan']['sha256']
        and request['registration_sha256']==preparation['study']['sha256'] and digest(encoded(request))==sealed['request_content_sha256'],'Exact registered W0 model and request required')
    for key in ['builder','worker','hosted_entry']:checked(preparation[key])
    require(preparation['schema']=='shared_W0_CowRest_connector_local_preparation_v1' and not preparation['raw_human_uploaded'] and not preparation['new_filtered_targets_in_overlays'],'Prepared scope changed')
    require(preparation['worker']['sha256']==pin(native.__file__)['sha256'],'Prepared native routing changed')
    study=read(checked(preparation['study']));require(study['schema']=='shared_W0_CowRest_connector_native_study_v1' and not study['accepted'] and study['first_native_comparison']['expected_owner']==sealed['job']['account'],'Registered scientific scope changed')
    metadata,_,fp=deploy.kaggle.prepare_job(sealed['job'])
    require(fp==sealed['source_fingerprint'] and metadata['is_private'] and metadata['enable_gpu'] and not metadata['enable_tpu']
        and metadata['machine_shape']=='NvidiaTeslaT4' and metadata['kernel_sources']==[] and metadata['dataset_sources']==[sealed['dataset']['ref']],'Local exact private GPU source changed')
    overlay=uploaded_overlay(audit,sealed);expected=expected_overlay(base_repo,deploy,sealed,preparation,model)
    require(set(overlay)==set(expected) and all(overlay[k]==expected[k] for k in expected)
        and preparation['overlay_hashes']=={k:digest(v) for k,v in expected.items()},'Full uploaded model/source/config allowlist differs')
    verify_bootstrap(deploy,sealed,overlay,model)
    if allow_prepared:require(sealed['status']=='prepared_local' and 'submission' not in sealed,'Local preflight cannot treat a remote run as prepared')
    else:
        require(sealed['status']=='exact_private_v1' and sealed['submission']['version_number']==1 and sealed['submission']['ref']==request['ref'],'Exact submitted private-v1 required')
        att=read(Path(deployment).with_name('official_start_attestation.json'))
        require(att['ref']==request['ref'] and att['version_number']==1 and att['source_fingerprint']==sealed['source_fingerprint']
            and att['is_private'] and att['enable_gpu'] and not att['enable_tpu'] and att['machine_shape']=='NvidiaTeslaT4','Official exact GPU/private/source attestation missing')
    return dict(deploy=deploy,audit=audit,sealed=sealed,preparation=preparation,request=request,inputs=model,uploaded=overlay,expected=expected,study=study,
        remote=dict(ref=request['ref'],version=1,owner=sealed['job']['account'],job=sealed['job']['job']))
@contextmanager
def fixture_scope(audit):
    old=audit.sized.verify_kinetic;audit.sized.verify_kinetic=fixture.verifier(audit.sized)[0]
    try:yield
    finally:audit.sized.verify_kinetic=old
def decode_role(ctx,archive,role):
    audit=ctx['audit'];old=audit.verify_trial;capture={}
    def remember(*a,**kw):
        value=old(*a,**kw);require(not capture,'Only one role trial expected');capture['arm']=value[2][25.];return value
    audit.verify_trial=remember
    try:
        with fixture_scope(audit):result=core.raw_trial_core(request=ctx['request'],role=role,inputs=ctx['inputs'],deployment=ctx['sealed'],
            archive=archive,overlay=ctx['uploaded'],approved_python_sources={k:v for k,v in ctx['expected'].items() if k.endswith('.py')},audit=audit,support=support,native=native)
    finally:audit.verify_trial=old
    require('arm' in capture,'Missing raw role summary');return dict(result,arm=capture['arm'])
def reference_rows(ctx):
    m=ctx['inputs']['manifest'];bank=read(checked(m['pins']['reference_R3_bank']));review=read(checked(m['pins']['reference_R3_review']))
    require(review['status']=='passed' and review['verified_bank']['sha256']==m['pins']['reference_R3_bank']['sha256'],'Prior R3 reference not independently verified')
    record=bank['records'][0];require(record['repeat_ids']==[0,1,2] and record['intrinsic_parameters']==ctx['inputs']['identity']['intrinsic_parameters'],'Reference physical parameter mismatch')
    rows=[r for r in read(checked(record['endpoints'])) if r['repeat']==0];core.verify_streams(rows,ctx['inputs']['plan'],[0])
    lock=read(checked(m['pins']['reference_lock']));target=read(checked(lock['target']))
    require(lock['DT_slope']==1. and lock['DT_offset_s']==.40484409904298024 and target['observations']==14324,'Behavioral target/clock changed')
    return rows,target
def replay_reference_arrays(ctx,archive,result):
    from behavioral.research.final_wang_native import load_archive
    review=read(checked(ctx['study']['required_reference_raw_replay']));bank=read(checked(review['verified_bank']));old=read(checked(bank['deployment']))
    oldarchive,_=ctx['audit'].complete_inventory(checked(bank['inventory']),Path(bank['deployment']['path']).parent,
        dict(ref=old['job']['kernel_slug'],version=1,owner=old['job']['account'],job=old['job']['job']))
    old_id=bank['records'][0]['physical_trial_identity'];new_id=result['physical_trial_identity'];comparisons=0
    for b in range(36):
        paths=[f'wang_fit/native/trials/{identity}/repeat-00/batch-{b:04d}/' for identity in [old_id,new_id]]
        pairs=[]
        for a,p in zip([oldarchive,archive],paths):
            proof=read(a.verified[p+'verified.json']);pairs.append(load_archive(a.verified[p+proof['activity']]))
        require(all(PHYSICAL_ARRAYS<=a.keys() for a in pairs),'Reference physical arrays missing')
        for key in sorted(PHYSICAL_ARRAYS):
            x,y=(np.asarray(a[key]) for a in pairs);require(x.dtype==y.dtype and x.shape==y.shape and np.array_equal(x,y,equal_nan=True),'Reference physical-array mismatch: '+key);comparisons+=1
    return dict(batches=36,array_comparisons=comparisons,all_raw_reference_arrays_exact=True)
def collect(base_repo,deployment,inventory,output):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    from behavioral.research.filtered_wang_target import score_native
    cpu,wall=time.process_time(),time.monotonic();output=Path(output);require(not output.exists(),'Preserve existing collector outputs')
    with numerical_slot(state_lock,ROOT.parent/'work/native_intrinsic_observer_coordination'):
        ctx=intake(base_repo,deployment);audit=ctx['audit'];archive,inventory_pin=audit.complete_inventory(inventory,Path(deployment).parent,ctx['remote'])
        source=read(archive.verified['wang_fit/source_identity.json']);stage=read(archive.verified['wang_fit/stage_result.json']);published=read(archive.verified['wang_fit/native_stage_measurements.json'])
        expected=dict(schema='shared_W0_CowRest_connector_native_stage_identity_v1',task='4class',package_sha256=ctx['sealed']['package_sha256'],request_sha256=ctx['sealed']['request_content_sha256'],phase='all',full_images=720,
            input_identity_sha256=ctx['request']['input_identity_sha256'],geometry_sha256=ctx['request']['geometry_sha256'],protocol_sha256=ctx['request']['protocol_sha256'])
        require(source==stage['identity']==expected and stage['schema']=='shared_W0_CowRest_connector_native_stage_v1' and stage['status']=='native_stage_measured'
            and not stage['accepted'] and not stage['raw_human_outcomes_uploaded'] and stage['trials']==['reference','candidate']
            and stage['measurements_sha256']==archive.files['wang_fit/native_stage_measurements.json']['sha256'] and set(published)=={'reference','candidate'},'Terminal stage/model provenance changed')
        gate=read(archive.verified['wang_fit/fresh_technical_gate_receipt.json']);require(gate['schema']=='shared_W0_CowRest_connector_fresh_technical_gate_v1'
            and gate['request_sha256']==ctx['sealed']['request_content_sha256'] and gate['ref']==ctx['request']['ref'] and gate['version_number']==1 and gate['seed']==2026110201,'Fresh technical receipt mismatch')
        approval='wang_fit/'+gate['original_anchor_approval'];require(archive.files[approval]['sha256']==gate['original_anchor_approval_sha256'],'Fresh original anchor proof changed')
        oldrows,target=reference_rows(ctx);results={};seconds=0.
        for role in ['reference','candidate']:
            value=decode_role(ctx,archive,role);require(len(value['proof_names'])==38 and len(value['rows'])==720,'Incomplete all720 native role')
            require(approval.removesuffix('/replay/approved.json') in value['approved_seed_replay'][2026110201],'Fresh original replay approval belongs to another seed/root')
            with core.arm_identities(audit,support,native,ctx['request'],role):audit.verify_producer_summary(published,25.,value['arm'],value['physical_trial_identity'],role,
                ctx['inputs']['identity']['intrinsic_parameters'],value['protocol'],(0,),'all',list(range(720)),ctx['inputs']['identity']['geometry'],ctx['inputs']['plan'])
            require(all(published[role].get(k)==v for k,v in native.proof_metadata(ctx['request'],role,'data').items()),'Actual published role metadata differs')
            for name in value['proof_names']:
                proof=read(archive.verified[name]);a,b=proof['native_start'],proof['native_end'];require(math.isfinite(a) and math.isfinite(b) and 0<=a<=b,'Actual native interval missing');seconds+=b-a
            results[role]=value
        require(results['reference']['rows']==oldrows,'New reference does not replay matching archived actualR0')
        raw_replay=replay_reference_arrays(ctx,archive,results['reference'])
        scores={role:score_native(target,value['rows'],.40484409904298024,reference_rows=results['reference']['rows']) for role,value in results.items()}
        output.mkdir(parents=True);cost=put(output/'cost_ledger.json',dict(schema='shared_W0_CowRest_actual_native_cost_v1',native_device_seconds=seconds,
            device_seconds_scope='Verified DATA and nominal controls; compile/fixtures/overlap/billed wall not invented',authoritative_job_wall_seconds=None,
            prior_measured_costs=ctx['study']['prior_costs'],prior_W0_native_cost_ledger=read(checked(ctx['study']['required_reference_raw_replay']))['cost_ledger'],synthetic=False,fantasy=False))
        records=[]
        for role,value in results.items():
            records.append(dict(role=role,task='4class',repeat_ids=[0],intrinsic_parameters=ctx['inputs']['identity']['intrinsic_parameters'],class_gain_spec=ctx['inputs']['identity']['class_gain_spec'],
                effective_DATA_head_file_sha256=native.proof_metadata(ctx['request'],role,'data')['effective_DATA_head_file_sha256'],
                objective_defined=bool(scores[role]['actual_native_objective']),
                physical_trial_identity=value['physical_trial_identity'],endpoints=put(output/(role+'_endpoints.json'),value['rows']),score=put(output/(role+'_score.json'),scores[role]),
                raw_native_validation=put(output/(role+'_native_validation.json'),{k:v for k,v in value.items() if k not in ['rows','arm']})))
        guard_delta={k:scores['candidate']['metrics'][k]-scores['reference']['metrics'][k] for k in GUARDS}
        bank=dict(schema=BANK_SCHEMA,status='independently_verified_native_bank',task='4class',deployment=pin(deployment),local_preparation=pin(Path(deployment).with_name('local_preparation.json')),
            inventory=inventory_pin,source=pin(__file__),core_source=pin(core.__file__),source_identity=source,target=read(checked(ctx['preparation']['prepared_run']))['tasks']['4class']['target'],
            input_manifest=ctx['preparation']['candidate_input'],study=ctx['preparation']['study'],cost_ledger=cost,records=records,reference_array_replay=raw_replay,
            five_guard_deltas=guard_delta,all_five_point_guards_nonworse=all(v<=1e-12 for v in guard_delta.values()),actual_R1_only=True,
            neural_SEM_not_estimated_from_R1=True,paired_R3_and_final_R10_still_required=True,
            no_probabilistic_choice_decoder=True,no_fitted_DT_regression=True,confidence_not_scored=True,accepted=False,final_identity_locked=False,
            collector_CPU_seconds=time.process_time()-cpu,collector_wall_seconds=time.monotonic()-wall)
        result=put(output/'verified_bank.json',bank)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['base-repo','deployment','inventory','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(collect(a.base_repo,a.deployment,a.inventory,a.output)))
