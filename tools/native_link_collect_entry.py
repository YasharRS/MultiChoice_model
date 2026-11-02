"""Explicit two-shard collector entry appended to the preserved raw verifier.

This source is read by the development derivation tool, not imported alone.
"""


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent native review')
    manifest=read(jobs);deployment=read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==2,'Exact two disjoint head shards required')
    output.mkdir(parents=True);entries=[];candidates=[];seen=set();paths=set()
    for job in manifest['jobs']:
        entry=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(entry)
        if entry['status']!='verified':continue
        rows=[json.loads(line) for line in Path(entry['endpoint_path']).read_text().splitlines() if line.strip()]
        for candidate in job['native_plan']['candidates']:
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==candidate['id']],key=lambda r:r['index'])
            require(len(selected)==720 and {r['index'] for r in selected}==set(range(720)),'Missing qualified K4 head images')
            context=candidate['evidence_case'];require(context not in seen,'A head shard was executed twice');seen.add(context)
            for row in selected:
                p=row['physical_native_path'];key=tuple(p[k] for k in ('ref','version','batch','slot','seed'))
                require(key not in paths,'A native path is duplicated');paths.add(key)
            path=output/(context+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            reference=job['native_plan']['reference_candidate']['id'];threshold=str(job['decision_readout']['threshold_hz'])
            preferred=entry['preferred_controls'][reference][threshold];background=entry['background_crossings'][reference][threshold]
            candidates.append(dict(task='4class',context=context,candidate=candidate,endpoint_path=str(path),endpoint_sha256=sha(path),
                readout_eligible=background<=1 and preferred['eligible'],native_paths=720,native_repeats_per_image=1,
                final_R10_confirmation=False,fold_specific_head=True))
    result=dict(schema='native_link_K4_full_Wang_R1_bank_v1',run_id=manifest['run_id'],jobs_manifest=str(jobs),jobs_manifest_sha256=sha(jobs),
        deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,candidates=candidates,status='incomplete_or_invalid',
        native_data_paths=len(paths),goal_complete=False,independent_final_test=False)
    if all(e['status']=='verified' for e in entries):
        registration=read(manifest['jobs'][0]['native_link_registration']['path'])
        require(seen==set(registration['contexts']) and len(paths)==7200,'Full disjoint qualified bank required')
        result['status']='verified'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],jobs=[dict(ref=e['ref'],status=e['status'],errors=e['errors']) for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
