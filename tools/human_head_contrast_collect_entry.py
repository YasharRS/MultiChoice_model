"""Entry appended to the source-derived full raw-spike verifier."""


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent native review')
    manifest,dep=read(jobs),read(state);require(manifest['run_id']==dep['run_id'] and len(manifest['jobs'])==3,'Three disjoint contrast shards required')
    output.mkdir(parents=True);entries=[];candidates=[];seen=set();paths=set()
    for job in manifest['jobs']:
        entry=verify(job,dep['jobs'][job['job']],state.parent,output);entries.append(entry)
        if entry['status']!='verified':continue
        rows=[json.loads(line) for line in Path(entry['endpoint_path']).read_text().splitlines() if line.strip()]
        for c in job['native_plan']['candidates']:
            chosen=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==c['id']],key=lambda r:r['index'])
            require(len(chosen)==540 and {r['index'] for r in chosen}==set(range(540)),'Missing full-head condition coverage')
            key=c['evidence_case'],c['input_compression']['contrast_fraction'];require(key not in seen,'Duplicated condition shard');seen.add(key)
            for row in chosen:
                p=row['physical_native_path'];physical=tuple(p[k] for k in ('ref','version','batch','slot','seed'));require(physical not in paths,'Duplicated native path');paths.add(physical)
            path=output/(c['id']+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in chosen:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            ref=job['native_plan']['reference_candidate']['id'];h=str(job['decision_readout']['threshold_hz'])
            candidates.append(dict(task='3class',context=c['evidence_case'],contrast_fraction=key[1],candidate=c,endpoint_path=str(path),endpoint_sha256=sha(path),
                readout_eligible=entry['background_crossings'][ref][h]<=1 and entry['preferred_controls'][ref][h]['eligible'],
                native_paths=540,native_repeats_per_image=1,final_R10_confirmation=False,fold_specific_head=True))
    r=dict(schema='human_head_contrast_native_R1_bank_v1',status='incomplete_or_invalid',run_id=manifest['run_id'],jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),
        deployment_sha256=sha(state),jobs=entries,candidates=candidates,native_data_paths=len(paths),collector_sha256=sha(__file__),human_fit_accepted=False,goal_complete=False)
    if all(e['status']=='verified' for e in entries):
        reg=read(manifest['jobs'][0]['human_head_contrast_registration']['path']);expected={(h,c) for h in reg['contexts'] for c in (.5,.25)}
        require(seen==expected and len(paths)==4320,'All registered conditions required');r['status']='verified'
    write(output/'comparison.json',r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output);print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],jobs=r['jobs'])))
    raise SystemExit(0 if r['status']=='verified' else 2)
