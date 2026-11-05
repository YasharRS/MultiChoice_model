"""Versioned independent preflight: compare immutable nominal proofs apart from costs.

No upload, neural simulation, observer fitting or human held-out access.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from copy import deepcopy
import argparse,ast,base64,hashlib,json,lzma,math,re,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.preflight_incumbent_precision_jobs import read,bind,bound,digest,require,COLD as OLD_COLD
from tools.kaggle_parallel_vision import write_json,registered_profiles
from tools.incumbent_repeat_compare_sources import verify
from tools.review_incumbent_repeat_compare_nominal import verify_prior_nominal
from tools.review_K4_reference_repeat_equivalence import verify_reference
from behavioral.research.incumbent_repeat_compare_contract import SOURCE_CONTRACT
from behavioral.research.incumbent_repeat_compare_plan import reconstruct_plan,dispatch,DATA_PHASE,CURRENT_PHASE,VARIANCE_ANCHOR_PHASE
from behavioral.research.incumbent_repeat_compare_input import batch_input
from behavioral.research.class_shared_coupling_input import batch_input as a1_input
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
SCHEMA='goal34_registered_K4_t5_paired_precision_R3_confirmation'
COLD=OLD_COLD.replace('incumbent_precision_','incumbent_repeat_compare_')


def embedded_job(path):
    nb=read(path);cells=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
    require(len(cells)==1,'One immutable bootstrap cell required')
    code=''.join(cells[0]) if isinstance(cells[0],list) else cells[0]
    tree=ast.parse(code);node=next(n for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets))
    literal=node.value.args[0].args[0].args[0]
    require('import behavioral.research.incumbent_repeat_compare_gpu as worker' in code
        and 'brian2==2.10.1' in code and 'brian2cuda==1.0b1' in code
        and "code/'validation_evidence/protected_kinetics'" in code
        and 'time.monotonic()+43200' in code,'Pinned actual comparative worker/bootstrap differs')
    return json.loads(lzma.decompress(base64.b64decode(ast.literal_eval(literal))))


def anchor_input(portable,descriptor,e,g):
    path=(portable/descriptor['relative_path']).resolve()
    require(path.is_relative_to(portable) and descriptor['version']==1 and digest(path)==descriptor['sha256'],
        'Actual R0 fixture changed or escaped source')
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['input_evidence'],e)
        require(float(z['gain_hz'])==g,'Actual R0 physical gain differs')


def independent_input_check(cap,batch,cfg,actual):
    """Compare against the unmodified a1 parent, then embed bins ourselves."""
    e,g,slots,p,rates,audit=actual;a=float(batch['setting']['circuit']['sensory_event_scale'])
    require(a in (1.,1.5),'Only the two locked physical conditions')
    neutral=deepcopy(batch);neutral['setting']['circuit']['sensory_event_scale']=1.
    oe,og,ov,op,old_rates,_=a1_input(cap,neutral,cfg)
    require(np.array_equal(e,oe) and slots==ov and g==og/a
        and dict(p.to_dict(),sensory_event_scale=1.)==op.to_dict()
        and p.to_dict()==batch['setting']['circuit'],'Frozen evidence/gain/physical identity changed')
    np.testing.assert_allclose(rates*a,old_rates,rtol=0,atol=2e-12)
    require(rates.shape==(30000,20,4) and not rates[:500].any() and not rates[10500:].any()
        and np.isfinite(rates).all() and np.all(rates>=0) and rates.max()*.0001<=1,
        'Clock, nonnegative Hz or spike-generator domain differs')
    edges=np.rint(np.linspace(50,1050,31)/.1).astype(int)
    for t,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        np.testing.assert_allclose(rates[lo:hi],np.broadcast_to(e[:,t,:]*g,(hi-lo,20,4)),rtol=0,atol=2e-12)
    padded=set(range(20))-set(slots)
    require(not padded or not rates[:,sorted(padded)].any(),'Padding created additional sensory input')
    if not e.any():require(not rates.any(),'Zero evidence created sensory spikes')
    return float(rates.max()),float(np.max(np.abs(rates*a-old_rates)))


REVIEW_SCHEMA='registered_goal34_independent_preflight_cost_review_v2'
TOP_LEVEL_COST_FIELDS=('actual_process_seconds','wall_seconds')


def review_policy(registration,jobs,output):
    require(registration is not None,'A prospective independent review registration is required')
    review=read(registration)
    require(review.get('schema')==REVIEW_SCHEMA and review.get('status')=='registered_before_preflight_replay'
        and review.get('allowed_exact_cost_fields')==list(TOP_LEVEL_COST_FIELDS),
        'Only the two explicitly registered top-level cost fields may differ')
    require(review['jobs_manifest']==bind(jobs) and Path(review['output_path']).resolve()==Path(output).resolve(),
        'Exact assembled jobs and fresh output path must be registered')
    require(review['original_preflight_source']==bind(ROOT/'tools/preflight_incumbent_repeat_compare_jobs.py')
        and review['original_preflight_source']['sha256']=='3a23c59c132c9890498f56dabc2bd6bdee7e62a4c8ab44d5cf5cdc358a0e7b7c'
        and review['review_source']==bind(Path(__file__)),
        'Frozen original and new independent-review sources required')
    bound(review['scientific_registration'])
    failure=bound(review['failure_proof'])
    require(failure.get('status')=='demonstrated_cost_only_exact_dictionary_mismatch'
        and failure.get('all_non_cost_fields_identical') is True
        and set(failure.get('differing_fields',[]))<=set(TOP_LEVEL_COST_FIELDS)
        and failure['manifest']==review['jobs_manifest']
        and failure['registration']==review['scientific_registration']
        and failure['source']==review['original_preflight_source'],
        'Cause-verified original failure must belong to these immutable inputs')
    return review


def compare_nominal_proofs(producer,replayed):
    require(set(producer)==set(replayed) and set(TOP_LEVEL_COST_FIELDS).issubset(producer),
        'Nominal proof keys/cost records changed')
    for proof in (producer,replayed):
        require(all(type(proof[n]) in (int,float) and math.isfinite(proof[n]) and proof[n]>0
            for n in TOP_LEVEL_COST_FIELDS),'Both actual positive finite runtime costs must be retained')
    keep=lambda proof:{k:v for k,v in proof.items() if k not in TOP_LEVEL_COST_FIELDS}
    require(keep(producer)==keep(replayed),'Frozen reused nominal scientific proof differs')
    return dict(ignored_exact_top_level_fields=list(TOP_LEVEL_COST_FIELDS),
        original_producer={n:producer[n] for n in TOP_LEVEL_COST_FIELDS},
        fresh_independent_replay={n:replayed[n] for n in TOP_LEVEL_COST_FIELDS},
        all_other_fields_exact=True,costs_discarded_or_zeroed=False)


def preflight(jobs,output,*,review_registration=None):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    review=review_policy(review_registration,jobs,output)
    require(not output.exists(),'Preserve every independent preflight')
    tick,cpu=time.monotonic(),time.process_time();manifest=read(jobs);derived=verify(ROOT)
    require(derived.get('source_adapters_complete') is True,'Incomplete comparative source contract')
    design=bound(manifest['native_measurement_design']);reg=bound(design['registration'])
    require(design['registration']==review['scientific_registration'],'Review scientific registration differs')
    require(reg['schema']==SCHEMA and reg['task']=='4class' and reg['context']=='source_0'
        and reg['repeats']==[1,2] and reg['amplitudes']==[1.,1.5] and reg['observer_fitting'] is False
        and reg['held_human_outcomes_used'] is False,'Prospective locked choice-only comparison required')
    require(len(manifest['jobs'])==2 and {j['account'] for j in manifest['jobs']}=={'yasharrshahir','yshahir'},
        'Two registered accounts only')
    parent=bound(reg['parent_measurement']);variance=bound(reg['variance_parent_measurement'])
    require(parent['status']=='valid' and variance['status']=='valid' and variance['parameters']=={'sensory_event_scale':1.5}
        and parent['task']==variance['task']=='4class' and parent['context']==variance['context']=='source_0'
        and parent['held_human_outcomes_read'] is False and variance['held_human_outcomes_read'] is False,
        'Exactly the two measured ownTRAIN conditions')
    eq=verify_reference(reg['reference_R10_bank'],parent['registration'])
    r10=bound(reg['reference_R10_bank']);ref=next(e for e in r10['jobs'] if e['task']=='4class')
    require(r10['status']=='verified' and r10['schema']=='current_trained_full_noisy_R10_bank_v1'
        and ref['full_repeated_coverage']['native_repeats_per_image']==10
        and ref['full_repeated_coverage']['final_R10_confirmation'] is True
        and digest(ref['endpoint_path'])==ref['endpoint_sha256'],'Actual complete cached R10 required')
    refs={(r['index'],r['repeat']):r for r in map(json.loads,Path(ref['endpoint_path']).read_text().splitlines())}
    require(len(refs)==7200 and set(refs)=={(i,r) for i in range(720) for r in range(10)},'Incomplete cached R10')
    pb=bound(parent['native_bank']);vb=bound(variance['native_bank'])
    require(variance['native_bank']==reg['variance_native_bank'],'Actual a1.5 bank differs')
    fixed=[next(e['candidate'] for e in b['candidates'] if e['task']=='4class' and e['parameter_key']==s['parameter_key'])
           for b,s in ((pb,parent),(vb,variance))]
    nominal=verify_prior_nominal(reg,expected_setting=fixed[1],policy=ref['decision_readout'])
    nominal_cost_accounting=compare_nominal_proofs(design['prior_a1p5_nominal'],nominal)
    profiles=registered_profiles();bundles={};seen=set();records=[];cold_wall=0.
    for job in manifest['jobs']:
        repeat=job['incumbent_repeat_compare_design']['static_design']['repeat']
        require(repeat in (1,2) and repeat not in seen and job['account']==reg['accounts'][str(repeat)]
            and job['incumbent_repeat_compare_design']==design['jobs'][job['job']],'Paired repeat/account/design ownership differs')
        seen.add(repeat);profile='personal' if job['account']=='yasharrshahir' else job['account']
        require(job['profile']==profile and profile in profiles and job['tasks']==['4class']
            and job['expected_version_number']==1 and job['required_GPU_workers']==2
            and job['requested_machine_shape']=='NvidiaTeslaT4','Exact isolated account/version/GPU contract differs')
        meta=read(Path(job['directory'])/'kernel-metadata.json');nb=Path(job['directory'])/meta['code_file']
        require(meta['is_private'] is True and meta['enable_gpu'] is True and not meta['enable_tpu']
            and meta['machine_shape']=='NvidiaTeslaT4' and meta['dataset_sources']==[job['bundle_input']['ref']]
            and not meta['kernel_sources'] and not meta['competition_sources'] and job['bundle_input']['is_private'] is True
            and job['bundle_input']['version']==1 and job['bundle_input']['ref'].split('/')[0]==job['account']
            and digest(nb)==job['notebook_sha256'],'Private exact owned code capsule differs')
        require(embedded_job(nb)=={n:v for n,v in job.items() if n!='notebook_sha256'},'Embedded executable job differs')
        bundle=Path(job['bundle_path']);portable=Path(job['evidence_origin_manifest']).parent.parent
        require(digest(bundle)==job['bundle_sha256']==job['bundle_input']['sha256'],'Complete source archive differs')
        if str(bundle) not in bundles:
            with zipfile.ZipFile(bundle) as z:
                sm=json.loads(z.read('source_manifest.json'))
                require(set(z.namelist())==set(sm['files'])|{'source_manifest.json'}
                    and len(z.namelist())==len(set(z.namelist())),'Foreign/duplicate source member')
                require(all(sm.get(n) is False for n in ('contains_human_data','human_outcomes_included','contains_vision_weights',
                    'human_response_targets_included','raw_human_records_included')),'Forbidden raw data/target payload')
                for name,h in sm['files'].items():
                    path=(portable/name).resolve();require(path.is_relative_to(portable),'Source escaped portable root')
                    with z.open(name) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==h,'Source member differs')
                    require(digest(path)==h,'Portable source differs')
                    if name.endswith('.py'):require(not re.search(rb'KGAT_[0-9a-fA-F]{32}',z.read(name)),'Credential-shaped source payload')
                for name in SOURCE_CONTRACT:require(sm['files'][name]==digest(ROOT/name),'Native interpretation differs')
                for name,h in reg['source_sha256'].items():require(digest(ROOT/name)==h,'Registered source changed')
                physics=portable/job['synaptic_CPU_reference']['relative_directory'];load_index(physics,4)
                report=read(physics/'report.json')
                require(report['passed'] and digest(physics/'report.json')==job['synaptic_CPU_reference']['manifest_sha256']
                    and digest(physics/'index.json')==job['CPU_portable_index_sha256'],'Current a1.5 CPU fixtures differ')
                require(any(fixed[1]['circuit'] in c['parameters'] for c in report['cases'] if c['task']=='4class'),
                    'Current CPU fixtures do not cover the selected a1.5 physical parameters')
                for name,h in report['source_hashes'].items():require(sm['files']['decision/'+name]==h,'CPU-validated neuronal source differs')
            log=output.parent/(output.stem+'_cold_4class.log');require(not log.exists(),'Preserve cold import logs')
            start=time.monotonic()
            with log.open('x') as stream:answer=subprocess.run([sys.executable,'-I','-c',COLD,str(portable)],cwd=portable,
                stdout=stream,stderr=subprocess.STDOUT,timeout=120,check=False)
            cold_wall+=time.monotonic()-start;require(answer.returncode==0,'Assembled actual worker cold import failed')
            bundles[str(bundle)]=ClassSharedEvidenceCapsule(portable/'class_shared_evidence',job['evidence_capsule']['manifest_sha256'],
                '4class',job['expected_checkpoint_sha256']['4class'])
        cap=bundles[str(bundle)];plan=reconstruct_plan(job,cap);allocation=dispatch(plan)
        require(plan['candidates']==fixed and job['decision_readout']==ref['decision_readout']
            and len(plan['batches'])==80 and allocation['current_anchor_batch_index']==6
            and allocation['variance_anchor_batch_index']==7,'Frozen paired identities/readout changed')
        descriptor=dict(source_bank_sha256=reg['variance_native_bank']['sha256'],
            source_review_sha256=reg['independent_variance_review']['sha256'],reused_control_paths=40,new_independent_controls=0)
        require(job['prior_a1p5_nominal']==descriptor,'Reused a1.5 controls cannot become independent new paths')
        cfg=WangConfig(4,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        paths=set();anchors=set();max_hz=0.;max_mean_error=0.
        for batch in plan['batches']:
            actual=batch_input(cap,batch,cfg);e,g,slots,p,rates,audit=actual
            hz,error=independent_input_check(cap,batch,cfg,actual);max_hz=max(max_hz,hz);max_mean_error=max(max_mean_error,error)
            if batch['phase'] in (CURRENT_PHASE,VARIANCE_ANCHOR_PHASE):
                descriptor=job['repeat_input_anchor' if batch['phase']==CURRENT_PHASE else 'repeat_compare_variance_anchor']
                anchor_input(portable,descriptor,e,g);anchors.add(batch['phase'])
            if batch['phase']!=DATA_PHASE:continue
            for slot in slots:
                item=batch['items'][slot];key=batch['setting']['id'],item['index'],item['repeat'];r=refs[item['index'],repeat]
                require(key not in paths and item['repeat']==repeat
                    and all(item[n]==r[n] for n in ('source_id','label','noise_level','index','repeat'))
                    and slot==item['expected_slot']==r['slot'] and r['native_seed']==job['native_seed']==2026110201
                    and refs[item['index'],0]['slot']!=slot,'Paired actual R10 image/seed/rotated slot differs')
                paths.add(key)
        require(anchors=={CURRENT_PHASE,VARIANCE_ANCHOR_PHASE}
            and paths=={(c['id'],i,repeat) for c in fixed for i in range(720)},'Missing paired input support or R0 anchor')
        records.append(dict(job=job['job'],repeat=repeat,case_ids=[c['id'] for c in fixed],native_new_paths=1440,
            current_R0_inputs_exact_for_both_conditions=True,all_cached_R10_streams_match=True,
            max_additional_Hz=max_hz,max_mean_drive_error=max_mean_error,canonical_batches=80))
    result=dict(schema='independent_paired_incumbent_precision_repeat_preflight_v34',status='verified_not_submitted',
        jobs_manifest=bind(jobs),registration=design['registration'],source_derivation=derived,jobs=records,
        technical_review_registration=bind(review_registration),nominal_replay_cost_accounting=nominal_cost_accounting,
        prior_a1p5_nominal=nominal,full720_reference_R10_R1_correspondence=eq,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,cold_wall_seconds=cold_wall,
        cold_process_seconds='not separately measured',new_fits=0,new_native_paths=0,
        raw_human_rows_read=False,held_human_outcomes_used=False,new_remote_submissions=0,
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--review-registration',type=Path,required=True)
    a=p.parse_args();r=preflight(a.jobs,a.output,review_registration=a.review_registration);print(json.dumps(dict(status=r['status'],jobs=len(r['jobs']))))
