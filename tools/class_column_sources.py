"""New typed subsetR3 hooks; retain the complete native numerical executor."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.class_shared_coupling_source import replace_once
from tools.joint_intrinsic_source import _function


def worker(root):
    s = (Path(root)/'behavioral/research/class_shared_coupling_gpu.py').read_text(encoding='utf-8')
    for suffix in ('input', 'plan'):
        s = s.replace('behavioral.research.class_shared_coupling_'+suffix,
            'behavioral.research.class_column_'+suffix)
    s = s.replace('two_gpu_class_shared_coupling_v33', 'two_gpu_class_column_pilot_v35')
    s = s.replace('class_shared_transfer_fixed_intrinsic_v33', 'class_column_fixed_t11_pilot_v35')
    s = replace_once(s, 'batch_input,metadata_capsule,verify_fixed_parent',
        'batch_input,metadata_capsule,verify_fixed_parent,verify_typed_center')
    s = replace_once(s, 'from behavioral.research.class_column_plan import PARENT_PHASE',
        'from behavioral.research.class_column_plan import PARENT_PHASE,CENTER_PHASE')
    s = replace_once(s, "varied_sensory_parameters=['mix','gain','temporal_tilt']",
        "varied_sensory_parameters=['u_cow','u_dog']")
    s = replace_once(s, "    write(Path(folder)/'batch.json',metadata);return metadata",
        "    if batch['phase']==CENTER_PHASE:\n"
        "        proof=verify_typed_center(raw,e,gain,job)\n"
        "        center_path=Path(folder)/'typed_center_verification.json';write(center_path,proof)\n"
        "        metadata['artifacts'][center_path.name]=dict(bytes=center_path.stat().st_size,sha256=sha(center_path))\n"
        "    write(Path(folder)/'batch.json',metadata);return metadata")
    return s.encode('utf-8')


ROWS = '''def validate_rows(rows,plan,policy):
    """Validate only this150-image/five-case actual repeat shard, never full540."""
    from behavioral.research.case_locked_readout import require_row_policy
    dispatch(plan)
    expected={(b['setting']['id'],i['index'],i['repeat']):(b,slot,i) for b in plan['batches'] if b['phase']==DATA_PHASE for slot,i in enumerate(b['items']) if i is not None}
    seen=set();paths=set();streams={};refs=set()
    for r in rows:
        if r['phase']!=DATA_PHASE:continue
        key=r['candidate'],r['index'],r['repeat'];require(key in expected and key not in seen,'Duplicated or unregistered column pilot path')
        b,slot,item=expected[key];require_row_policy(r,policy)
        require(r['task']=='3class' and r['setting']==b['setting'] and r['batch']==b['index']
            and r['slot']==slot==r['expected_slot']==item['expected_slot'] and r['split']=='test_noisy'
            and all(r[n]==item[n] for n in ('source_id','noise_level','label')),'Actual pilot image/slot/model alignment changed')
        p=r['physical_native_path'];physical=tuple(p[n] for n in ('ref','version','batch','slot','seed'));stream=p['seed'],slot
        group=r['candidate'],r['index'];streams.setdefault(group,set())
        require(p['version']==1 and p['seed']==NATIVE_SEED==r['native_seed'] and p['slot']==slot and p['batch']==b['index'] and physical not in paths and stream not in streams[group],'Physical pilot path/stream reused')
        require(isinstance(p['ref'],str) and p['ref'],'Exact notebook reference required')
        refs.add(p['ref']);streams[group].add(stream);paths.add(physical);seen.add(key)
    require(seen==set(expected) and len(paths)==750 and len(streams)==750
        and all(len(v)==1 for v in streams.values()) and len(refs)==1,'Complete actual150-image/five-point repeat shard required')
    return dict(status='verified',native_data_paths=len(paths),candidate_ids=plan['coverage']['candidate_ids'],
        image_indices=plan['coverage']['image_indices'],native_repeats_per_image_in_this_job=1,
        registered_repeat=plan['repeat_shard'],target_native_repeats_per_image=3,
        full_presented_stimulus_coverage=False,all_original_ownTRAIN_coverage=False,
        cached_image_paths=0,final_R10_confirmation=False,goal_complete=False)


def validate_union(shards,policy):
    require(len(shards)==3 and {s['plan']['repeat_shard'] for s in shards}=={0,1,2},'Exactly the three repeat shards required')
    first=shards[0]['plan'];paths=set();seen=set();streams={};refs=set()
    for shard in shards:
        p=shard['plan'];validate_rows(shard['rows'],p,policy)
        require(all(p[n]==first[n] for n in ('candidates','pilot_selection','TRAIN_signature','aggregate_mapping_sha256','point_parameters')),'Foreign family, source subset or point identity in union')
        for r in shard['rows']:
            if r['phase']!=DATA_PHASE:continue
            native=r['physical_native_path'];path=tuple(native[n] for n in ('ref','version','batch','slot','seed'))
            key=r['candidate'],r['index'],r['repeat'];group=r['candidate'],r['index'];stream=native['seed'],native['slot']
            require(path not in paths and key not in seen and stream not in streams.setdefault(group,set()),'A native repeat/path was relabelled or duplicated')
            paths.add(path);seen.add(key);streams[group].add(stream);refs.add(native['ref'])
    require(len(paths)==2250 and len(streams)==750 and all(len(v)==3 for v in streams.values()) and len(refs)==3,'Every pilot image/point needs3 actual native streams')
    return dict(status='verified',native_data_paths=2250,pilot_noisy_images=150,source_images=30,
        native_points=5,native_repeats_per_image_per_point=3,all_paths_new=True,cached_image_paths=0,
        full_presented_stimulus_coverage=False,all_original_ownTRAIN_coverage=False,
        final_R10_confirmation=False,human_fit_accepted=False,goal_complete=False)


'''


def validation(root):
    s = (Path(root)/'behavioral/research/class_shared_coupling_validation.py').read_text(encoding='utf-8')
    for suffix in ('gpu', 'plan'):
        s = s.replace('behavioral.research.class_shared_coupling_'+suffix,
            'behavioral.research.class_column_'+suffix)
    start = s.index('def validate_rows('); stop = s.index('def verify_old_anchor(', start)
    return (s[:start]+ROWS+s[stop:]).encode('utf-8')


def verify(root):
    root = Path(root)
    for name, derive in (('behavioral/research/class_column_gpu.py', worker),
            ('behavioral/research/class_column_validation.py', validation)):
        if (root/name).read_bytes() != derive(root):
            raise ValueError('Undeclared class-column adapter change: '+name)
    old = (root/'behavioral/research/class_shared_coupling_gpu.py').read_text(encoding='utf-8')
    new = worker(root).decode()
    for name in ('worker_environment', 'validate_counts', 'verify_old_anchor',
            'merge_worker_results', 'physical_device', 'child'):
        if _function(old, name) != _function(new, name):
            raise ValueError('Frozen native stepping/device execution changed: '+name)
    old = (root/'behavioral/research/class_shared_coupling_validation.py').read_text(encoding='utf-8')
    new = validation(root).decode()
    for name in ('verify_old_anchor', 'verify_parallel'):
        if _function(old, name) != _function(new, name):
            raise ValueError('Original CPU/CUDA/old-anchor/concurrency verifier changed: '+name)
    return dict(status='new_class_column_subset_R3_hooks_verified', native_child_AST_unchanged=True,
        CPU_CUDA_old_anchor_parallel_proofs_AST_unchanged=True,
        all2250_image_paths_new=True, source_adapters_complete=True,
        collector_available=(root/'tools/collect_class_column_native.py').is_file(), execution_ready=False,
        remaining='Independently preflight capsules, current t11 CPU fixtures, source membership, actual account quota and storage before any dispatch',
        actual_CUDA_qualification=False, held_human_outcomes_used=False, human_fit_accepted=False)


def materialize(root):
    root = Path(root)
    for name, derive in (('behavioral/research/class_column_gpu.py', worker),
            ('behavioral/research/class_column_validation.py', validation)):
        path = root/name; raw = derive(root)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError('Preserve different existing adapter: '+name)
        if not path.exists():
            path.write_bytes(raw)
    return verify(root)


if __name__ == '__main__':
    print(materialize(ROOT))
