"""Independent portable input replay against saved actual parent inputs.

No simulation, fitting, behavioral outcome scoring, or target counts are used.
The eight box corners check sensory math only, not scientific model performance.
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
from pathlib import Path
from copy import deepcopy
import argparse, itertools, json, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from tools.score_goal33_native_point import read, bind, bound
from tools.kaggle_parallel_vision import write_json
from tools.windows_artifact_inventory import WindowsArtifactInventory
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule, CASE, batch_input
from bridge.synaptic_image_capsule import batch_input as parent_batch_input
from behavioral.research.joint_intrinsic_image_plan import load_capsule as load_parent, DATA_PHASE
from behavioral.research.goal33_shared_coupling import transform
from decision.config import WangConfig


def require(condition, message):
    if not condition: raise ValueError(message)


def review(preparation, output):
    output = Path(output)
    if output.exists(): raise FileExistsError('Keep every independent input review')
    cpu, tick = time.process_time(), time.monotonic(); prep = read(preparation)
    reg = bound(prep['registration']); direction_review = bound(reg['direction_review'])
    original_preparation = bound(direction_review['manifest']); tasks = {}
    for task, spec in prep['tasks'].items():
        proposal = bound(original_preparation['tasks'][task]); k = int(task[0])
        root = Path(spec['manifest']['path']).parent; cap = ClassSharedEvidenceCapsule(root,
            spec['manifest']['sha256'], task, spec['original_checkpoint_sha256'])
        require(cap.manifest['parameters'] == dict(mix=0., gain=1., temporal_tilt=0.), 'Identity control required first')
        parent_score = bound(proposal['parent_measurement']); bank = bound(parent_score['native_bank'])
        entry = next(e for e in bank['candidates'] if e['task'] == task and e['parameter_key'] == parent_score['parameter_key'])
        manifest = bound(bank['jobs_manifest']); state = bound(bank['terminal_state']); run_root = Path(bank['terminal_state']['path']).parent
        job = next(j for j in manifest['jobs'] if j['job'] == entry['job'])
        inv = WindowsArtifactInventory(run_root/'artifact_inventory'/(job['job']+'.json'), job, state['jobs'][job['job']], run_root)
        cfg = WangConfig(k, batch_size=20, seed=job['native_seed'], stim_on_ms=50, stim_off_ms=1050)
        p = cap.manifest['parent']; parent = load_parent(root.parent/p['directory'], p['manifest_sha256'], task,
                                                        spec['original_checkpoint_sha256'])
        require(entry['candidate']['circuit'] == p['circuit'], 'Fixed incumbent circuit changed')
        require(parent.cases[p['case']]['positive_scale95'] == p['positive_scale95'], 'Static TRAIN scale changed')
        raw = parent.arrays[p['case']]['test_noisy']
        independent_parent = raw.copy() if p['contrast'] == 1 else p['contrast']*raw+(1-p['contrast'])*raw.mean(2,keepdims=True)
        require(independent_parent.tobytes() == cap.arrays[CASE]['test_noisy'].tobytes(), 'Identity does not preserve parent evidence bytes')
        C, strength = cap.direction, cap.maximum_strength
        require(np.all(C >= 0) and np.allclose(C.sum(1), 1, atol=1e-12, rtol=0), 'Invalid learned transfer row masses')
        z = np.arange(30, dtype=float)*2/29-1; corner_proofs=[]
        for mix, gain, tilt in itertools.product((0.,1.),(.5,1.25),(-.5,.5)):
            B = np.eye(k)+mix*strength*(C-np.eye(k))
            independent = np.einsum('ntj,jk->ntk',independent_parent,B)*gain*(1+tilt*z)[None,:,None]
            actual = transform(independent_parent,C,strength,mix=mix,gain=gain,temporal_tilt=tilt)
            require(np.all(B >= 0) and np.min(np.diag(B)) >= .5-1e-12, 'Transfer reverses class semantics')
            require(np.allclose(actual,independent,atol=1e-14,rtol=1e-14), 'Independent transfer formula differs')
            require(np.all(actual >= 0) and np.isfinite(actual).all(), 'Invalid sensory rates')
            require(np.allclose(actual.sum(2),independent_parent.sum(2)*gain*(1+tilt*z)[None,:],atol=1e-13,rtol=1e-13),
                    'Class mixing hides image-specific normalization')
            empty=transform(np.zeros_like(raw),C,strength,mix=mix,gain=gain,temporal_tilt=tilt)
            require(np.all(empty == 0), 'Zero sensory input acquired activity')
            future=independent_parent.copy();future[:,15:] *= 1.01
            altered=transform(future,C,strength,mix=mix,gain=gain,temporal_tilt=tilt)
            require(np.array_equal(actual[:,:15],altered[:,:15]), 'Future bins changed earlier evidence')
            maximum=float(actual.max()*cap.gain_hz(CASE,16. if k==3 else 8.))
            require(maximum*.0001 <= 1, 'Sensory Poisson domain exceeded')
            corner_proofs.append(dict(mix=mix,gain=gain,temporal_tilt=tilt,maximum_rate_hz=maximum))
        indices=set(); batches=0; control_inputs=[]
        for b in job['native_plan']['batches']:
            if b['index'] < 3: continue  # independently retained original visual anchor is a separate runtime gate
            new=deepcopy(b);new['setting'].update(evidence_case=CASE,contrast=1.,mapping_sha256=cap.cases[CASE]['mapping_sha256'])
            old_e,old_g,old_slots,old_phys,old_schedule,_=parent_batch_input(parent,b,cfg)
            e,g,slots,phys,schedule,audit=batch_input(cap,new,cfg)
            require(np.array_equal(e,old_e) and g==old_g and slots==old_slots and phys.to_dict()==old_phys.to_dict()
                    and np.array_equal(schedule,old_schedule), 'Actual twenty-slot parent schedule is not bit-exact')
            path=f"human_outputs/batches/batch_{b['index']:04d}/"
            meta=inv.json(path+'batch.json')
            require(meta['native_seed']==job['native_seed'] and meta['items']==b['items'], 'Saved physical seed/slot input metadata differs')
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as archive:
                require(np.array_equal(archive['input_evidence'],e) and float(archive['gain_hz'])==g,
                        'Identity differs from saved actually executed native input')
            if b['phase']==DATA_PHASE:
                require(audit['class_shared_transfer_applied'], 'Image transfer missing')
                for slot in slots:
                    item=b['items'][slot];require(item['expected_slot']==slot and item['repeat']==0, 'Paired physical slot/repeat changed')
                    indices.add(item['index'])
                batches+=1
            else:
                require(audit['controls_test_circuit_not_end_to_end_image_quality'] and not audit['class_shared_transfer_applied'],
                        'Direct nominal controls mislabeled end-to-end evidence')
                control_inputs.append(b['index'])
        require(indices==set(range(180*k)), 'Incomplete actual parent input coverage')
        tasks[task]=dict(status='independently_verified_identity_inputs_not_new_native_fit',
            capsule_manifest=spec['manifest'],parent_native_bank=parent_score['native_bank'],
            actual_parent_job=job['kernel_slug'],actual_parent_version=1,
            identity_actual_input_images=len(indices),identity_native_input_batches=batches,
            physical_slot_seed_clock_schedule_byte_exact=True,static_TRAIN_scale_unchanged=True,
            new_effective_mapping_sha256=cap.cases[CASE]['mapping_sha256'],
            direct_circuit_control_batches=control_inputs,full_box_sensory_corner_proofs=corner_proofs,
            no_new_native_spikes_or_behavioral_scores=True)
    result=dict(schema='independent_class_shared_capsule_input_review_v33',
        status='verified_identity_and_sensory_domain_not_native_fit',preparation=bind(preparation),
        reviewer=bind(__file__),tasks=tasks,held_human_outcomes_read=False,new_fits=0,
        new_native_paths=0,new_remote_submissions=0,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.preparation,a.output);print(json.dumps(dict(status=r['status'],new_native_paths=0)))
