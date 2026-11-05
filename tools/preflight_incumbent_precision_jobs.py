"""Independent assembled-source and mean-matched-input review before upload.

This performs no native simulation, behavioral fitting or held-out scoring.
The archived mean drive is checked explicitly; Poisson shot variance is a
nominal limit, not a claim that Bernoulli finite-step variance scales exactly.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from copy import deepcopy
import argparse,ast,base64,hashlib,json,lzma,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.kaggle_parallel_vision import write_json,registered_profiles
from tools.incumbent_precision_sources import verify
from behavioral.research.incumbent_precision_contract import SOURCE_CONTRACT
from behavioral.research.incumbent_precision_plan import reconstruct_plan,dispatch,DATA_PHASE,PARENT_PHASE,CURRENT_PHASE
from behavioral.research.incumbent_precision_input import batch_input
from behavioral.research.class_shared_coupling_input import batch_input as retained_input
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def bind(path):return dict(path=str(Path(path).resolve()),sha256=digest(path))
def bound(spec):
    require(bind(spec['path'])==spec,'Bound registration/parent changed')
    return read(spec['path'])


def embedded_job(path):
    nb=read(path);sources=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
    require(len(sources)==1,'Exactly one immutable bootstrap code cell required')
    source=sources[0];source=''.join(source) if isinstance(source,list) else source
    tree=ast.parse(source)
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets))
    call=assignment.value
    literal=call.args[0].args[0].args[0]
    value=json.loads(lzma.decompress(base64.b64decode(ast.literal_eval(literal))))
    require('import behavioral.research.incumbent_precision_gpu as worker' in source
        and "code/'validation_evidence/protected_kinetics'" in source
        and "brian2==2.10.1" in source and "brian2cuda==1.0b1" in source
        and 'time.monotonic()+43200' in source,'Actual bootstrap/module/CPU path/dependencies differ')
    return value


COLD=r'''import importlib,json,sys
from pathlib import Path
code=Path(sys.argv[1]).resolve();sys.path.insert(0,str(code))
modules=('behavioral.research.incumbent_precision_gpu','behavioral.research.incumbent_precision_validation',
 'behavioral.research.incumbent_precision_input','behavioral.research.incumbent_precision_plan',
 'decision.protected_kinetic_validation')
for name in modules:importlib.import_module(name)
checked=[]
for name,module in list(sys.modules.items()):
 if name.split('.')[0] not in ('behavioral','decision','bridge','tools'):continue
 path=getattr(module,'__file__',None)
 if path is not None:
  p=Path(path).resolve()
  if not p.is_relative_to(code):raise ValueError('Source escaped assembled package: '+name+' '+str(p))
  checked.append(name)
print(json.dumps(dict(status='isolated_imports_verified',modules=len(checked))))
'''


def preflight(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    require(not output.exists(),'Preserve each independent preflight')
    tick,cpu=time.monotonic(),time.process_time();manifest=read(jobs);sourceproof=verify(ROOT)
    require(len(manifest['jobs'])==4 and len({j['account'] for j in manifest['jobs']})==4,'Exactly four independent registered accounts required')
    design=bound(manifest['native_measurement_design']);reg=bound(design['registration'])
    seen=set();cache={};records=[];cold_seconds=0.;profiles=registered_profiles()
    for job in manifest['jobs']:
        task=job['tasks'][0];amplitude=job['incumbent_precision_design']['amplitude'];key=task,amplitude
        require(key not in seen and amplitude in reg['amplitudes'],'Duplicate/unregistered physical candidate')
        seen.add(key);spec=reg['tasks'][task]
        require(job['account'] in spec['accounts'] and spec['accounts'].index(job['account'])==reg['amplitudes'].index(amplitude),'Prospective account/amplitude allocation differs')
        expected_profile='personal' if job['account']=='yasharrshahir' else job['account']
        require(job['profile']==expected_profile and expected_profile in profiles,
            'Assigned isolated authentication profile is absent or mismatched')
        require(job['incumbent_precision_design']==design['jobs'][job['job']],'Declared design differs')
        require(job['kernel_slug'].split('/')[0]==job['account'] and job['expected_version_number']==1
            and job['requested_machine_shape']=='NvidiaTeslaT4' and job['required_GPU_workers']==2
            and job['bundle_input']['is_private'] is True and job['bundle_input']['version']==1
            and job['bundle_input']['ref'].split('/')[0]==job['account'],'Private exact account/version/GPU contract differs')
        meta=read(Path(job['directory'])/'kernel-metadata.json');nb=Path(job['directory'])/meta['code_file']
        require(meta['is_private'] is True and meta['enable_gpu'] is True and meta['enable_tpu'] is False
            and meta['id']==job['kernel_slug'] and meta['dataset_sources']==[job['bundle_input']['ref']]
            and meta['kernel_sources']==[] and digest(nb)==job['notebook_sha256'],'Notebook metadata/immutable source differs')
        require(embedded_job(nb)=={n:v for n,v in job.items() if n!='notebook_sha256'},'Embedded notebook JOB differs from submitted manifest')
        bundle=Path(job['bundle_path']);require(digest(bundle)==job['bundle_sha256']==job['bundle_input']['sha256'],'Source capsule hash differs')
        portable=bundle.parents[0]
        portable=Path(job['evidence_origin_manifest']).resolve().parent.parent
        if str(bundle) not in cache:
            with zipfile.ZipFile(bundle) as archive:
                names=archive.namelist();sm=json.loads(archive.read('source_manifest.json'))
                require(len(names)==len(set(names)) and set(names)==set(sm['files'])|{'source_manifest.json'},'Duplicate/uninventoried source member')
                require(all(sm[n] is False for n in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included','raw_human_records_included'))
                    and sm['contains_human_TRAIN_learned_class_transfer'] is True and sm['connector_weights_frozen'] is True,'Human payload/supervision declaration differs')
                for name,sha in sm['files'].items():
                    p=(portable/name).resolve();require(p.is_relative_to(portable),'Source path escapes portable root')
                    with archive.open(name) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==sha,'Archived member differs: '+name)
                    require(digest(p)==sha,'Portable member differs: '+name)
                require(read(portable/'source_manifest.json')==sm,'Portable manifest differs')
                for name in SOURCE_CONTRACT:require(sm['files'][name]==digest(ROOT/name),'Scientific/executor source drift: '+name)
                for name,sha in reg['source_sha256'].items():require(digest(ROOT/name)==sha,'Registered preparation source drift: '+name)
            log=output.parent/(output.stem+'_cold_'+task+'.log');require(not log.exists(),'Preserve cold import logs')
            cstart=time.monotonic()
            with log.open('x') as stream:
                answer=subprocess.run([sys.executable,'-I','-c',COLD,str(portable)],cwd=portable,
                    stdout=stream,stderr=subprocess.STDOUT,timeout=120,check=False)
            elapsed=time.monotonic()-cstart;cold_seconds+=elapsed
            require(answer.returncode==0,'Assembled package failed isolated import: '+str(log))
            cap=ClassSharedEvidenceCapsule(portable/'class_shared_evidence',job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            require(cap.settings==spec['frozen_input_parameters'] and cap.manifest['parent']['circuit']==spec['circuit'],'Frozen selected incumbent input/intrinsics changed')
            physics=portable/job['synaptic_CPU_reference']['relative_directory'];pr=read(physics/'report.json')
            require(pr['status']=='verified' and pr['passed'] and pr['full_neurons_per_replica']==2000
                and pr['registration']==design['registration'] and digest(physics/'report.json')==job['synaptic_CPU_reference']['manifest_sha256']
                and digest(physics/'index.json')==job['CPU_portable_index_sha256'],'Full-neuron physical evidence differs')
            load_index(physics,int(task[0]));cache[str(bundle)]=(cap,sm,bind(log),elapsed)
        cap,sm,coldlog,elapsed=cache[str(bundle)]
        plan=reconstruct_plan(job,cap);allocation=dispatch(plan)
        require(len(plan['batches'])==int(task[0])*9+7 and allocation['current_anchor_batch_index']==6,'Canonical shifted image/control plan differs')
        cfg=WangConfig(int(task[0]),batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        current_seen=False;maximum=0.;n=0;maxerr=0.;slots_seen={}
        for b in plan['batches']:
            e,g,valid,physical,rates,audit=batch_input(cap,b,cfg)
            require(e.shape==(20,30,int(task[0])) and rates.shape==(30000,20,int(task[0]))
                and np.isfinite(rates).all() and np.all(rates>=0) and float(rates.max())*.0001<=1,'Actual Hz/geometry/domain differs')
            require(not rates[:500].any() and not rates[10500:].any(),'Stimulus clock/window changed')
            require(physical.to_dict()==b['setting']['circuit'] and not e[[s for s in range(20) if s not in valid]].any(),'Physical arguments/padding differ')
            maximum=max(maximum,float(rates.max()))
            changed=b['phase'] in (DATA_PHASE,'background_control','rotating_control') and b['index']>=4
            neutral=deepcopy(b)
            if changed:neutral['setting']['circuit']['sensory_event_scale']=1.
            pe,pg,pv,pp,pr,pa=retained_input(cap,neutral,cfg)
            np.testing.assert_array_equal(e,pe);require(valid==pv,'Retained evidence/slot mapping changed')
            if changed:
                require(physical.sensory_event_scale==amplitude and audit['compensating_rate_divisor']==amplitude,'Registered compensation missing')
                np.testing.assert_array_equal(rates,pr/amplitude);require(g==pg/amplitude,'Additional sensory gain divided twice or not at all')
                maxerr=max(maxerr,float(np.max(np.abs(rates*amplitude-pr))))
            else:
                np.testing.assert_array_equal(rates,pr);require(g==pg and physical.to_dict()==pp.to_dict(),'Technical a1 replay transformed')
            # Independent exact-step temporal embedding, not construct_schedule.
            edges=np.rint(np.linspace(50.,1050.,31)/.1).astype(int)
            for t,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                np.testing.assert_allclose(rates[lo:hi],np.broadcast_to(e[:,t,:]*g,(hi-lo,20,int(task[0]))),rtol=0,atol=2e-12)
            if b['phase']==CURRENT_PHASE:
                anchor=job['precision_input_anchor'];require(anchor['version']==1 and digest(portable/anchor['relative_path'])==anchor['sha256'],'Preserved current-image anchor differs')
                with np.load(portable/anchor['relative_path'],allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['input_evidence'],e);require(float(z['gain_hz'])==g,'Current a1 input differs from its actual prior native trajectory')
                require(b['index']==6 and not changed and physical.sensory_event_scale==1.,'Current anchor must stay unscored and unmodified')
                current_seen=True
            if b['phase']==DATA_PHASE:
                n+=len(valid)
                for slot in valid:
                    item=b['items'][slot];require(item['index'] not in slots_seen and item['expected_slot']==slot,'Changed image/index/physical slot')
                    sample=cap.samples['test_noisy'][item['index']]
                    require(all(item[x]==sample[x] for x in ('source_id','label','noise_level')),'Image/source/class/noise alignment differs')
                    slots_seen[item['index']]=slot
        require(current_seen and n==180*int(task[0]) and set(slots_seen)==set(range(n)),'Incomplete full noisy image input coverage')
        require(maxerr<=2e-12,'Expected sensory jump*rate differs from fixed incumbent')
        records.append(dict(job=job['job'],task=task,ref=job['kernel_slug'],amplitude=amplitude,
            full_presented_noisy_inputs=n,canonical_batches=len(plan['batches']),source_sha256=job['bundle_sha256'],
            maximum_step_probability=maximum*.0001,maximum_expected_jump_rate_error=maxerr,
            current_a1_anchor_input_exact=True,independent_grid_embedding_verified=True,
            mean_matching_verified=True,variance_claim='nominal Poisson shot variance; finite-step Bernoulli correction retained',
            cold_source_import=coldlog,actual_CUDA_still_requires_worker_gates=True))
    require(seen=={(t,a) for t in reg['tasks'] for a in reg['amplitudes']},'Missing registered task/amplitude')
    result=dict(schema='independent_incumbent_precision_source_input_preflight_v34',status='verified_not_submitted',
        jobs_manifest=bind(jobs),registration=design['registration'],source_derivation=sourceproof,jobs=records,
        source_sha256=bind(__file__)['sha256'],actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,cold_import_wall_seconds=cold_seconds,cold_process_seconds='not separately measured',
        raw_human_rows_or_targets_included=False,new_fits=0,new_native_paths=0,new_remote_submissions=0,
        cold_import_scope='Actual Kaggle worker/plan/input/physical-gate modules; offline collector runs from preserved local repository dependencies',
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=preflight(a.jobs,a.output);print(json.dumps(dict(status=r['status'],jobs=len(r['jobs']))))
