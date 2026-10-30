"""Merge independently verified shards only after full native repeat coverage."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.repeated_validation import validate_rows
from bridge.evidence_capsule import EvidenceCapsule


def merge(proofs,bank,task,output):
    proofs=list(map(Path,proofs));bank=Path(bank);output=Path(output)
    if output.exists():raise FileExistsError('Keep full native confirmations immutable')
    if len(proofs)!=len({p.resolve() for p in proofs}):raise ValueError('Duplicate shard proof')
    manifest=read(bank/'manifest.json');capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),task,manifest['tasks'][task]['checkpoint_sha256'])
    entries=[];cohorts=set();bindings=[];rows=[]
    for path in proofs:
        value=read(path)
        if value['schema']!='robust_wang_verified_bank_v1' or value['status']!='verified':raise ValueError('Independently verified raw native shards required')
        entry=next(j for j in value['jobs'] if j['task']==task)
        jobs_path=ROOT/'dist/kaggle_parallel_vision'/value['run_id']/'jobs_manifest.json'
        if sha(jobs_path)!=value['jobs_manifest_sha256']:raise ValueError('Verified submitted manifest changed')
        job=next(j for j in read(jobs_path)['jobs'] if j['kernel_slug']==entry['ref'])
        inventory=ROOT.parent/'work/kaggle_parallel_vision'/value['run_id']/'artifact_inventory'/(job['job']+'.json')
        if sha(inventory)!=entry['inventory_sha256'] or sha(job['bundle_path'])!=entry['source_bundle_sha256']:raise ValueError('Verified source/inventory changed after native collection')
        if entry['status']!='verified' or 'full_repeated_coverage' not in entry:raise ValueError('A search bank is not full repeated confirmation')
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Verified endpoint payload changed')
        if entry['sensory_reconstruction']['local_bank_manifest_sha256']!=sha(bank/'manifest.json'):raise ValueError('Different sensory bank in a shard')
        entries.append(entry);cohorts.add(value['cohort_sha256']);rows.extend(read_endpoints(entry['endpoint_path']))
        bindings.append(dict(proof=str(path.resolve()),sha256=sha(path),ref=entry['ref'],version=entry['version']))
    if len(cohorts)!=1:raise ValueError('Mixed human cohorts')
    first=entries[0];coverage=first['full_repeated_coverage'];count=coverage['shard_count'];repeats=coverage['native_repeats_per_image']
    if {e['full_repeated_coverage']['shard_index'] for e in entries}!=set(range(count)) or len(entries)!=count:raise ValueError('A native shard is missing or duplicated')
    for entry in entries:
        if entry['full_repeated_coverage']['shard_count']!=count or entry['full_repeated_coverage']['native_repeats_per_image']!=repeats:raise ValueError('Shard coverage protocols differ')
        for key in ('native_seed','decision_readout','locked_candidate','evaluation_lock_sha256','allowed_confidence'):
            if entry[key]!=first[key]:raise ValueError('Selected model/readout differs across shards')
    coverage,data=validate_rows(rows,capsule,first['locked_candidate'],first['decision_readout'],repeats=repeats,neural_seed=first['native_seed'])
    h=str(first['decision_readout']['threshold_hz']);candidate=first['locked_candidate']['id']
    eligible=all(e['threshold_eligibility'][candidate].get(h,False) for e in entries)
    output.mkdir(parents=True);destination=output/(task+'_endpoints.jsonl')
    with destination.open('x') as stream:
        for row in data:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    result=dict(schema='robust_wang_full_repeated_bank_v1',status='verified',cohort_sha256=next(iter(cohorts)),
        evaluation_lock_sha256=first['evaluation_lock_sha256'],inputs=bindings,human_outcomes_used_for_native_execution=False,
        independent_final_test=False,goal_complete=False,control_note='Same-seed controls recur across shards; they are not additional independent control replications.',
        jobs=[dict(task=task,status='verified',endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),
            threshold_eligibility={candidate:{h:eligible}},allowed_confidence=first['allowed_confidence'],native_trials=len(data),full_repeated_coverage=coverage,
            background_crossings_by_shard=[e['background_crossings'] for e in entries])])
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--proofs',type=Path,nargs='+',required=True)
    for name in ('bank','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True)
    a=p.parse_args();r=merge(a.proofs,a.bank,a.task,a.output);print(r['status'])
