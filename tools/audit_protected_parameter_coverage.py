"""Metadata-only coverage of actual native paths using protected output heads.

No human or model response/time/confidence values enter this audit. A declared
parameter is not counted without a hash-bound endpoint under a verified bank.
Repeated readout views do not become extra neural trajectories. Coverage alone
does not imply a point is technically eligible or behaviorally useful.
"""
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.log_gain_native_api import bind,read

HEADS={'9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591':'3class',
       '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c':'4class'}


def references(value):
    if isinstance(value,dict):
        if isinstance(value.get('endpoint_path'),str) and value.get('endpoint_sha256'):
            yield dict(path=value['endpoint_path'],sha256=value['endpoint_sha256'])
        if isinstance(value.get('path'),str) and value['path'].endswith('.jsonl') and value.get('sha256'):
            yield {k:value[k] for k in ('path','sha256')}
        for item in value.values():yield from references(item)
    elif isinstance(value,list):
        for item in value:yield from references(item)


def audit(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every parameter coverage snapshot')
    tick,cpu=time.monotonic(),time.process_time();work=ROOT.parent/'work';root=work/'kaggle_parallel_vision'
    endpoint_sources=defaultdict(list);banks=[];jobs={};capsule_proofs={};unresolved=set()
    for bank in sorted(root.glob('*/verified*/comparison.json')):
        value=read(bank)
        if value.get('status')!='verified':continue
        refs=list(references(value))
        if not refs:continue
        record=bind(bank);banks.append(record)
        manifest=ROOT/'dist/kaggle_parallel_vision'/bank.parent.parent.name/'jobs_manifest.json'
        if manifest.exists():
            for job in read(manifest)['jobs']:jobs[job['kernel_slug']]=job
        for ref in refs:
            p=Path(ref['path']).resolve()
            if not p.is_relative_to(work) or not p.name.endswith('.jsonl'):raise ValueError('Unexpected endpoint path')
            endpoint_sources[(str(p),ref['sha256'])].append(record)
    points={};sources=[];physical_identity={}
    for (path,digest),proofs in sorted(endpoint_sources.items()):
        if bind(path)['sha256']!=digest:raise ValueError('Verified endpoint changed: '+path)
        n=0
        with Path(path).open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);setting=row.get('setting',{});head=setting.get('mapping_sha256')
                if row.get('split')!='test_noisy':continue
                native=row.get('physical_native_path')
                if not native or native['version']!=1:continue
                # Some legacy human-head programs declared the original visual
                # basis hash in setting.mapping_sha256. Resolve the actual head
                # from that exact submitted job's hash-bound sensory capsule.
                case=setting.get('evidence_case','')
                if case.startswith(('source_','subject_')) and head not in HEADS:
                    job=jobs.get(native['ref'],{});origin=job.get('evidence_origin_manifest')
                    if origin and job.get('evidence_origin_manifest_sha256'):
                        spec=dict(path=origin,sha256=job['evidence_origin_manifest_sha256'])
                        if origin not in capsule_proofs:
                            if bind(origin)!=spec:raise ValueError('Submitted human-head capsule changed')
                            capsule_proofs[origin]=dict(spec=spec,manifest=read(origin))
                        ctx=capsule_proofs[origin]['manifest'].get('contexts',{}).get(case,{})
                        head=ctx.get('mapping_sha256',head)
                    else:unresolved.add(native['ref'])
                if head not in HEADS:continue
                task=HEADS[head]
                if row.get('task')!=task:raise ValueError('Output-head task mismatch')
                stable={k:v for k,v in setting.items() if k not in ('id',)}
                stable['resolved_output_head_sha256']=head
                canonical=json.dumps(stable,sort_keys=True,separators=(',',':'))
                key=hashlib.sha256(canonical.encode()).hexdigest()
                physical=tuple(native[k] for k in ('ref','version','batch','slot','seed'))
                # Endpoint views can name the same frozen evidence differently.
                # Preserve those views but count unique physical paths globally.
                physical_identity.setdefault(physical,set()).add(key)
                if key not in points:points[key]=dict(task=task,setting=stable,paths=set(),sources=set(),images=set(),repeats=set(),policies=set())
                p=points[key];p['paths'].add(physical);p['images'].add(row['index']);p['sources'].add((path,digest));p['repeats'].add(row['repeat'])
                policy=tuple(row.get(k) for k in ('readout_rule','threshold_hz','readout_gate_fraction','readout_dwell_ms','readout_margin_hz'))
                p['policies'].add(policy);n+=1
        if n:sources.append(dict(endpoint=dict(path=path,sha256=digest),verified_banks=proofs,metadata_rows_examined=n))
    rendered=[];values={task:defaultdict(set) for task in HEADS.values()}
    for key,p in sorted(points.items()):
        circuit=p['setting'].get('circuit',{})
        for name,v in circuit.items():
            if isinstance(v,(int,float)):values[p['task']][name].add(v)
        rendered.append(dict(identity_sha256=key,task=p['task'],setting=p['setting'],actual_unique_native_paths=len(p['paths']),
            actual_physical_path_fingerprint=hashlib.sha256(json.dumps(sorted(p['paths'])).encode()).hexdigest(),
            images=len(p['images']),repeats=sorted(p['repeats']),native_readout_views=[list(v) for v in sorted(p['policies'],key=str)],
            endpoint_sources=[dict(path=p,sha256=h) for p,h in sorted(p['sources'])]))
    result=dict(schema='protected_head_actual_native_parameter_coverage_v30',status='verified_metadata_coverage_only',
        recorded_at=datetime.now(timezone.utc).isoformat(),protected_best=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),
        heads=HEADS,scanned_verified_banks=len(banks),scanned_bound_endpoints=len(endpoint_sources),matched_endpoint_sources=sources,
        legacy_head_aliases_resolved_from_submitted_capsules=[p['spec'] for p in capsule_proofs.values()],
        unresolved_human_capsule_references=sorted(unresolved),
        points=rendered,observed_image_path_parameter_values={t:{n:sorted(v) for n,v in fields.items()} for t,fields in values.items()},
        unique_physical_paths=len(physical_identity),physical_paths_with_multiple_setting_aliases=sum(len(v)>1 for v in physical_identity.values()),
        metadata_only=True,human_outcomes_read=False,native_choices_times_gaps_scored=False,
        scope='Head-matched actual image-path parameter coverage, including historical input gains/windows/policies and possibly ineligible controls. No observed value is treated as scientifically useful; new points require ownTRAIN evidence and exact full-model technical gates.',
        new_parameter_fits=0,new_neural_paths=0,human_fit_accepted=False,goal_complete=False,
        source=bind(__file__),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=audit(a.output);print(json.dumps(dict(status=r['status'],points=len(r['points']),unique_paths=r['unique_physical_paths'],parameter_values=r['observed_image_path_parameter_values'])))
