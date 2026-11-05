"""Independent source, exact-R10-slot and fixed-input preflight; no new paths."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from copy import deepcopy
import argparse,ast,base64,hashlib,json,lzma,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.preflight_incumbent_precision_jobs import read,bind,bound,digest,require,COLD as OLD_COLD
from tools.kaggle_parallel_vision import write_json,registered_profiles
from tools.incumbent_repeat_sources import verify
from behavioral.research.incumbent_repeat_contract import SOURCE_CONTRACT
from behavioral.research.incumbent_repeat_plan import reconstruct_plan,dispatch,DATA_PHASE,CURRENT_PHASE
from behavioral.research.incumbent_repeat_input import batch_input
from behavioral.research.class_shared_coupling_input import batch_input as old_input
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from tools.review_K4_reference_repeat_equivalence import verify_reference
COLD=OLD_COLD.replace('incumbent_precision_','incumbent_repeat_')


def embedded_job(path):
    nb=read(path);cells=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
    require(len(cells)==1,'One frozen bootstrap cell required')
    code=''.join(cells[0]) if isinstance(cells[0],list) else cells[0]
    tree=ast.parse(code);node=next(n for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='JOB' for t in n.targets))
    literal=node.value.args[0].args[0].args[0]
    require('import behavioral.research.incumbent_repeat_gpu as worker' in code
        and 'brian2==2.10.1' in code and 'brian2cuda==1.0b1' in code
        and "code/'validation_evidence/protected_kinetics'" in code,
        'Pinned actual worker/physics bootstrap differs')
    return json.loads(lzma.decompress(base64.b64decode(ast.literal_eval(literal))))


def preflight(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    require(not output.exists(),'Preserve each independent preflight')
    tick,cpu=time.monotonic(),time.process_time();manifest=read(jobs);sourceproof=verify(ROOT)
    design=bound(manifest['native_measurement_design']);reg=bound(design['registration'])
    require(reg['schema']=='goal34_registered_K4_t5_repeat_confirmation'
        and reg['context']=='source_0' and reg['task']=='4class' and reg['repeats']==[1,2]
        and reg['observer_fitting'] is False and reg['held_human_outcomes_used'] is False,
        'Prospective choice-only frozen identity confirmation required')
    require(len(manifest['jobs'])==2 and {j['account'] for j in manifest['jobs']}=={'yasharrshahir','yshahir'},
        'Only two explicitly free registered accounts required')
    parent=bound(reg['parent_measurement']);r10=bound(reg['reference_R10_bank'])
    require(parent['status']=='valid' and parent['task']=='4class' and parent['context']=='source_0'
        and parent['held_human_outcomes_read'] is False and r10['schema']=='current_trained_full_noisy_R10_bank_v1'
        and r10['status']=='verified','Frozen TRAIN-qualified t5 and independently verified originalR10 required')
    reference_equivalence=verify_reference(reg['reference_R10_bank'],parent['registration'])
    oldbank=bound(parent['native_bank']);oldentry=next(e for e in oldbank['candidates'] if e['parameter_key']==parent['parameter_key'] and e['task']=='4class')
    refentry=next(e for e in r10['jobs'] if e['task']=='4class')
    require(refentry['full_repeated_coverage']['native_repeats_per_image']==10
        and refentry['full_repeated_coverage']['final_R10_confirmation'] is True,'Actual cached R10 required')
    require(digest(refentry['endpoint_path'])==refentry['endpoint_sha256'],'Cached reference endpoints changed')
    refs={(r['index'],r['repeat']):r for r in map(json.loads,Path(refentry['endpoint_path']).read_text().splitlines())}
    require(len(refs)==7200 and set(refs)=={(i,r) for i in range(720) for r in range(10)},'Incomplete cached reference streams')
    profiles=registered_profiles();seen=set();bundles={};records=[]
    for job in manifest['jobs']:
        repeat=job['incumbent_repeat_design']['repeat'];require(repeat in (1,2) and repeat not in seen,'Missing or duplicate additional repeat')
        seen.add(repeat)
        require(job['incumbent_repeat_design']==design['jobs'][job['job']]
            and job['account']==reg['accounts'][str(repeat)],'Prospective repeat/account ownership differs')
        profile='personal' if job['account']=='yasharrshahir' else job['account']
        require(job['profile']==profile and profile in profiles and job['tasks']==['4class']
            and job['expected_version_number']==1 and job['required_GPU_workers']==2
            and job['requested_machine_shape']=='NvidiaTeslaT4','Isolated account/GPU/exact-version contract differs')
        meta=read(Path(job['directory'])/'kernel-metadata.json');nb=Path(job['directory'])/meta['code_file']
        require(meta['is_private'] is True and meta['enable_gpu'] is True and not meta['enable_tpu']
            and meta['dataset_sources']==[job['bundle_input']['ref']] and not meta['kernel_sources']
            and job['bundle_input']['is_private'] is True and job['bundle_input']['version']==1
            and job['bundle_input']['ref'].split('/')[0]==job['account']
            and digest(nb)==job['notebook_sha256'],'Private frozen source metadata differs')
        require(embedded_job(nb)=={n:v for n,v in job.items() if n!='notebook_sha256'},'Actual embedded job differs')
        bundle=Path(job['bundle_path']);portable=Path(job['evidence_origin_manifest']).parent.parent
        require(digest(bundle)==job['bundle_sha256']==job['bundle_input']['sha256'],'Complete source archive differs')
        if str(bundle) not in bundles:
            with zipfile.ZipFile(bundle) as z:
                sm=json.loads(z.read('source_manifest.json'))
                require(set(z.namelist())==set(sm['files'])|{'source_manifest.json'}
                    and len(z.namelist())==len(set(z.namelist())),'Uninventoried/duplicate source member')
                require(all(sm.get(n) is False for n in ('contains_human_data','human_outcomes_included','contains_vision_weights',
                    'human_response_targets_included','raw_human_records_included')),'Forbidden raw records/targets in source')
                for name,h in sm['files'].items():
                    p=(portable/name).resolve();require(p.is_relative_to(portable),'Unsafe source path')
                    with z.open(name) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==h,'Archive payload changed')
                    require(digest(p)==h,'Portable bytes changed')
                for name in SOURCE_CONTRACT:require(sm['files'][name]==digest(ROOT/name),'Declared native source differs')
                for name,h in reg['source_sha256'].items():require(digest(ROOT/name)==h,'Registered scientific source changed')
            log=output.parent/(output.stem+'_cold_4class.log');require(not log.exists(),'Preserve isolated import logs')
            with log.open('x') as stream:r=subprocess.run([sys.executable,'-I','-c',COLD,str(portable)],cwd=portable,
                stdout=stream,stderr=subprocess.STDOUT,timeout=120,check=False)
            require(r.returncode==0,'Assembled actual worker/plan failed isolated import')
            cap=ClassSharedEvidenceCapsule(portable/'class_shared_evidence',job['evidence_capsule']['manifest_sha256'],
                '4class',job['expected_checkpoint_sha256']['4class'])
            physics=portable/job['synaptic_CPU_reference']['relative_directory'];load_index(physics,4)
            require(digest(physics/'report.json')==job['synaptic_CPU_reference']['manifest_sha256']
                and digest(physics/'index.json')==job['CPU_portable_index_sha256'],'Retained full-neuron CPU fixtures differ')
            bundles[str(bundle)]=cap
        cap=bundles[str(bundle)];plan=reconstruct_plan(job,cap);allocation=dispatch(plan)
        require(plan['candidates']==[oldentry['candidate']] and job['decision_readout']==refentry['decision_readout']
            and len(plan['batches'])==43 and allocation['current_anchor_batch_index']==6,'Frozen K4t5 identity/readout changed')
        cfg=WangConfig(4,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        paths=set();maximum=0.;anchor=False
        for batch in plan['batches']:
            e,g,slots,p,rates,audit=batch_input(cap,batch,cfg);oe,og,ov,op,orr,oa=old_input(cap,batch,cfg)
            require(np.array_equal(e,oe) and g==og and slots==ov and np.array_equal(rates,orr)
                and p.to_dict()==op.to_dict()==batch['setting']['circuit'],'Unchanged input/native parameters differ')
            require(not rates[:500].any() and not rates[10500:].any() and np.isfinite(rates).all()
                and np.all(rates>=0) and rates.max()*.0001<=1,'Clock/Hz domain differs')
            edges=np.rint(np.linspace(50,1050,31)/.1).astype(int)
            for t,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                np.testing.assert_allclose(rates[lo:hi],np.broadcast_to(e[:,t,:]*g,(hi-lo,20,4)),rtol=0,atol=2e-12)
            maximum=max(maximum,float(rates.max()))
            if batch['phase']==CURRENT_PHASE:
                a=job['repeat_input_anchor'];require(digest(portable/a['relative_path'])==a['sha256'],'Current R0 anchor changed')
                with np.load(portable/a['relative_path'],allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['input_evidence'],e);require(float(z['gain_hz'])==g,'Current R0 input not exact')
                anchor=True
            if batch['phase']!=DATA_PHASE:continue
            for slot in slots:
                item=batch['items'][slot];key=item['index'],item['repeat'];ref=refs[key]
                require(key not in paths and item['repeat']==repeat
                    and all(item[n]==ref[n] for n in ('source_id','label','noise_level','index','repeat'))
                    and slot==item['expected_slot']==ref['slot']
                    and ref['native_seed']==job['native_seed']==2026110201,'Actual cached R10 image/stream/slot differs')
                require(refs[item['index'],0]['slot']!=slot,'Additional repetition duplicated old R0 stream')
                paths.add(key)
        require(anchor and paths=={(i,repeat) for i in range(720)},'Missing actual additional-repeat input support')
        records.append(dict(job=job['job'],repeat=repeat,native_new_paths=720,current_R0_input_exact=True,
            all_cached_R10_physical_streams_match=True,maximum_additional_Hz=maximum,canonical_batches=43))
    result=dict(schema='independent_incumbent_repeat_source_input_preflight_v34',status='verified_not_submitted',
        jobs_manifest=bind(jobs),registration=design['registration'],source_derivation=sourceproof,jobs=records,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        full720_reference_R10_R1_correspondence=reference_equivalence,
        cold_process_seconds='not separately measured',new_fits=0,new_native_paths=0,raw_human_rows_read=False,
        held_human_outcomes_used=False,new_remote_submissions=0,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=preflight(a.jobs,a.output);print(json.dumps(dict(status=r['status'],jobs=len(r['jobs']))))
