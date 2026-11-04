"""Independent source, native schedule and mean-preserving population audit."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.population_gain_api import read,sha,bind,DESIGN
from tools.kaggle_parallel_vision import prepare_job,write_json
from behavioral.research.population_gain_plan import reconstruct_plan,load_capsule,DATA_PHASE,population_weights
from bridge.synaptic_image_capsule import batch_input
from decision.config import WangConfig
from decision.synaptic_precision import SynapticCircuit


def check(jobs,output):
    tick,cpu=time.monotonic(),time.process_time()
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every input review')
    manifest,design=read(jobs),read(DESIGN)
    if len(manifest['jobs'])!=6 or len({j['account'] for j in manifest['jobs']})!=6:
        raise ValueError('Six explicitly assigned accounts required')
    for n,h in design['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered scientific source changed')
    if bind(design['protocol']['path'])!=design['protocol']:raise ValueError('Original protocol changed')
    protocol=read(design['protocol']['path']);cache={};records=[]
    for job in manifest['jobs']:
        prepare_job(job)
        spec=job['population_gain_design'];task=job['tasks'][0]
        if spec!=design['jobs'][job['job']] or not job['current_population_gain_v30']:
            raise ValueError('Registered gain/task/input ownership differs')
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Source ZIP changed')
        if not job['bundle_input']['is_private'] or job['bundle_input']['ref'].split('/')[0]!=job['account']:
            raise ValueError('Owned private exact source required')
        if job['bundle_sha256'] not in cache:
            with zipfile.ZipFile(job['bundle_path']) as z:
                raw=z.read('source_manifest.json');source=json.loads(raw)
                if hashlib.sha256(raw).hexdigest()!=job['source_manifest_sha256']:raise ValueError('Source manifest changed')
                if any(source[n] for n in ('contains_human_data','human_outcomes_included','human_response_targets_included','contains_vision_weights','contains_participant_targets','contains_participant_identifiers')):
                    raise ValueError('Forbidden raw human/target/identifier/weight payload')
                if set(z.namelist())!=set(source['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried source payload')
                for name,h in source['files'].items():
                    with z.open(name) as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest()!=h:raise ValueError('Source member changed')
                reference=json.loads(z.read('validation_evidence/synaptic_precision/report.json'))
                for name,h in reference['source_hashes'].items():
                    if source['files'].get('decision/'+name)!=h:raise ValueError('Independent CPU gate source changed')
            caproot=Path(job['evidence_origin_manifest']).parent
            capsule=load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
            cache[job['bundle_sha256']]=(source,capsule)
            root=caproot.parent
            probe="from pathlib import Path;import importlib,sys;root=Path(sys.argv[1]).resolve();mods=['behavioral.research.population_gain_gpu','behavioral.research.population_gain_validation','behavioral.research.population_gain_plan'];assert all(Path(importlib.import_module(m).__file__).resolve().is_relative_to(root) for m in mods);print('COLD_NATIVE_IMPORT_PASS')"
            env=dict(os.environ,PYTHONPATH=str(root))
            cold=subprocess.run([sys.executable,'-c',probe,str(root)],cwd=output.parent,env=env,capture_output=True,text=True,timeout=90)
            if cold.returncode or 'COLD_NATIVE_IMPORT_PASS' not in cold.stdout:raise RuntimeError('Cold source child import failed: '+cold.stderr[-800:])
        source,capsule=cache[job['bundle_sha256']]
        if source['contains_frozen_human_trained_heads']!=(task=='3class') or job['human_supervised_connector']!=(task=='3class'):
            raise ValueError('Human-supervised versus visual-only scope differs')
        plan=reconstruct_plan(job,capsule)
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        if spec['owner']['context']!='source_0' or spec['owner']['original_ownTRAIN_signature']!=fold['train_signature']:
            raise ValueError('Original ownTRAIN ownership differs')
        samples=capsule.samples['test_noisy'];ids=spec['image_indices'];sources={samples[i]['source_id'] for i in ids}
        if not sources<=set(fold['train_ids']) or len(sources)!=10*job['n_choices'] or len(ids)!=50*job['n_choices']:
            raise ValueError('Balanced ten TRAIN sources/class and all5noises required')
        cfg=WangConfig(job['n_choices'],batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        max_rate=0.;count=0
        for batch in plan['batches']:
            e,gain,valid,p,schedule,audit=batch_input(capsule,batch,cfg)
            if p!=SynapticCircuit() or p.to_dict()!=batch['setting']['circuit'] or schedule.shape!=(30000,20,job['n_choices']):
                raise ValueError('Unchanged default full physical model required')
            if not np.isfinite(schedule).all() or np.any(schedule<0) or schedule.max()>10000:
                raise ValueError('Invalid actual physical Hz domain; never clip')
            if np.any(schedule[:500]) or np.any(schedule[10500:]):raise ValueError('Sensory50--1050ms envelope differs')
            if batch['index']>=3:
                neutral=json.loads(json.dumps(batch));neutral['setting']['gain']=spec['base']['gain']
                e0,g0,s0,p0,r0,a0=batch_input(capsule,neutral,cfg)
                if p0!=p or s0!=valid:raise ValueError('Gain changed circuit or replica support')
                if batch['phase']==DATA_PHASE:
                    if not np.array_equal(e,e0) or gain!=g0*spec['gain_fraction'] or not np.allclose(schedule,r0*spec['gain_fraction'],rtol=1e-14,atol=1e-12):
                        raise ValueError('Only common sensory gain may change; no normalization/reencoded evidence')
                elif not np.array_equal(schedule,r0):raise ValueError('Nominal fixed-rate controls changed with gain')
            for slot in range(20):
                if slot not in valid and np.any(schedule[:,slot]):raise ValueError('Padding creates sensory input')
            boundaries=np.rint(np.linspace(50.,1050.,31)/.1).astype(int)
            for b,(start,stop) in enumerate(zip(boundaries[:-1],boundaries[1:])):
                if not np.allclose(schedule[start:stop],e[:,b,:][None,:,:]*gain,rtol=1e-14,atol=1e-12):
                    raise ValueError('Temporal bin/zero evidence/replica/Hz alignment differs')
            max_rate=max(max_rate,float(schedule.max()));count+=1
        records.append(dict(job=job['job'],account=job['account'],task=task,gain_fraction=spec['gain_fraction'],
            actual_gain=plan['candidates'][0]['gain'],native_paths=plan['coverage']['native_data_paths'],canonical_batches=count,
            max_physical_rate_hz=max_rate,source_count=len(sources),head_sha256=spec['base']['mapping_sha256'],
            original_ownTRAIN_signature=fold['train_signature'],unchanged_default_physics=True,
            data_schedules_exactly_common_gain_scaled=True,synthetic_controls_fixed40Hz=True))
    for family in ('moderate','wide'):
        for weight in (0.,.13,.5,1.):
            values=population_weights(family,weight)
            if abs(sum(values.values())-1)>1e-14 or abs(sum(g*w for g,w in values.items())-1)>1e-14 or min(values.values())<0:
                raise ValueError('Population mean-preserving mixture identity failed')
    result=dict(schema='independent_six_account_persistent_gain_input_preflight_v30',status='verified_not_submitted',
        checked_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),registration=bind(DESIGN),jobs=records,
        planned_actual_paths=sum(r['native_paths'] for r in records),new_human_fits=0,new_GPU_submissions=0,
        raw_human_outcomes_read=False,runtime_CUDA_and_old_native_anchor_still_mandatory=True,
        population_mixture_is_not_extra_neural_repetitions=True,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=check(args.jobs,args.output)
    print(json.dumps(dict(status=result['status'],jobs=len(result['jobs']),actual_paths=result['planned_actual_paths'])))
