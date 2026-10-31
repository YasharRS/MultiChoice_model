"""Test exact native replay after an evidence-only capsule extension.

Different source ZIP hashes are allowed only when all non-evidence payloads
and every historical evidence/model/sample file are byte-identical. Compare
the complete same-seed/slot reference anchor, not just its decision accuracy.
This does not merge historical outputs or create independent repetitions.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from decision.extended import ExtendedCircuit
from tools.audit_native_control_repeatability import preserved,canonical_events,array_comparison


def extension_payloads(left,right):
    """An appended evidence case cannot silently change the runtime or old inputs."""
    with zipfile.ZipFile(left) as a,zipfile.ZipFile(right) as b:
        for z in (a,b):
            if len(z.namelist())!=len(set(z.namelist())):raise ValueError('Duplicate ZIP member')
            manifest=json.loads(z.read('source_manifest.json'))
            if set(z.namelist())!=set(manifest['files'])|{'source_manifest.json'}:
                raise ValueError('Source ZIP has unbound payloads')
            if any(hashlib.sha256(z.read(name)).hexdigest()!=digest for name,digest in manifest['files'].items()):
                raise ValueError('Source payload hash mismatch')
        selection_path='evidence_inputs/visual_train_selection.json'
        old=set(a.namelist())-{'source_manifest.json','evidence_inputs/manifest.json',selection_path}
        old_runtime={p for p in old if not p.startswith('evidence_inputs/')}
        new_runtime={p for p in b.namelist() if p!='source_manifest.json' and not p.startswith('evidence_inputs/')}
        if old_runtime!=new_runtime or any(p not in b.namelist() or a.read(p)!=b.read(p) for p in old):
            raise ValueError('Historical runtime, model, sample or evidence bytes changed')
        am=json.loads(a.read('evidence_inputs/manifest.json'));bm=json.loads(b.read('evidence_inputs/manifest.json'))
        for task,entry in am['tasks'].items():
            for name,case in entry['cases'].items():
                if bm['tasks'][task]['cases'].get(name)!=case:raise ValueError('Historical evidence metadata changed')
        selection_note=None
        if selection_path in a.namelist():
            old_selection=json.loads(a.read(selection_path));new_selection=json.loads(b.read(selection_path))
            for key,value in old_selection.items():
                if key=='selection':
                    # The old summary also listed K4, although this source only
                    # contained K3 evidence. Dropping that unused task is not a
                    # change to any executed mapping or native input.
                    for task in am['tasks']:
                        for name,record in value[task].items():
                            if new_selection[key][task].get(name)!=record:raise ValueError('Historical TRAIN selection changed')
                elif new_selection.get(key)!=value:raise ValueError('Historical selection provenance changed')
            selection_note=dict(historical_task_records_unchanged=list(am['tasks']),
                omitted_unexecuted_tasks=sorted(set(old_selection['selection'])-set(new_selection['selection'])),
                summary_bytes_changed=a.read(selection_path)!=b.read(selection_path))
        return dict(unchanged_runtime_files=len(old_runtime),unchanged_historical_payloads=len(old),selection_summary=selection_note)


def anchor_signature(batch):
    s=batch['setting']
    if s['id']!='coupling-0' or s['evidence_case']!='reference-global-temporal':
        raise ValueError('Only the original global reference is an anchor')
    if len(batch['items'])!=20:raise ValueError('Twenty physical replica slots required')
    for slot,item in enumerate(batch['items']):
        # R1 search plans encode the physical slot by list position; later
        # repeated plans additionally store expected_slot. Both are preserved.
        if item is not None and 'control' not in item and (item.get('expected_slot',slot)!=slot or item.get('split')!='test_noisy'):
            raise ValueError('Actual image/slot alignment differs')
    return fingerprint(dict(phase=batch['phase'],circuit=ExtendedCircuit.from_dict(s['circuit']).to_dict(),
        evidence_case=s['evidence_case'],mapping_sha256=s['mapping_sha256'],gain=s['gain'],
        contrast=s['contrast'],window_ms=s['window_ms'],items=batch['items']))


def audit(left_paths,right_paths,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve replay audits independently')
    left,li,lb=preserved(*left_paths);right,ri,rb=preserved(*right_paths)
    if left['tasks']!=['3class'] or right['tasks']!=left['tasks'] or left['seed']!=right['seed']:
        raise ValueError('Same three-class task and native seed required')
    payload=extension_payloads(left['bundle_path'],right['bundle_path'])
    def anchors(job):
        selected=[b for b in job['native_plan']['batches'] if b['setting']['id']=='coupling-0']
        result={anchor_signature(b):b for b in selected}
        if len(result)!=len(selected) or not result:raise ValueError('Unique complete reference batches required')
        return result
    aa,bb=anchors(left),anchors(right)
    if set(aa)!=set(bb):raise ValueError('The complete reference source/noise/control/slot plan differs')
    records=[]
    for key in sorted(aa):
        a,b=aa[key],bb[key];ap=f"human_outputs/batches/batch_{a['index']:04d}/";bp=f"human_outputs/batches/batch_{b['index']:04d}/"
        am,bm=li.json(ap+'batch.json'),ri.json(bp+'batch.json')
        if am['native_seed']!=bm['native_seed'] or am['input_window_ms']!=bm['input_window_ms']:
            raise ValueError('Actual source seed or input window differs')
        af=li.bound(ap+'activity.npz',am['artifacts']['activity.npz']);bf=ri.bound(bp+'activity.npz',bm['artifacts']['activity.npz'])
        with np.load(af,allow_pickle=False) as a_arrays,np.load(bf,allow_pickle=False) as b_arrays:
            comparison=array_comparison(canonical_events(a_arrays),canonical_events(b_arrays))
        records.append(dict(signature=key,left_batch=a['index'],right_batch=b['index'],phase=a['phase'],
            actual_paths=sum(i is not None for i in a['items']),left_activity_sha256=sha(af),right_activity_sha256=sha(bf),**comparison))
    exact=all(r['exact'] for r in records)
    result=dict(schema='evidence_extension_native_anchor_v1',status='exact_native_replay' if exact else 'native_events_differ',
        left=lb,right=rb,payload=payload,comparisons=records,all_reference_batches=len(records),
        compared_native_paths=sum(r['actual_paths'] for r in records),paired_historical_comparison_supported=exact,
        merged_historical_paths=0,new_neural_trials=0,historical_paths_are_new_repetitions=False,
        scope='Exact replay applies only to the measured same-source/seed/slot reference. No unmeasured path or biological reliability claim.',
        code_sha256=sha(__file__),goal_complete=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for side in ('left','right'):
        for name in ('jobs','state','proof'):p.add_argument('--'+side+'-'+name,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit((a.left_jobs,a.left_state,a.left_proof),(a.right_jobs,a.right_state,a.right_proof),a.output)
    print(json.dumps({k:result[k] for k in ('status','all_reference_batches','compared_native_paths','paired_historical_comparison_supported')}))
