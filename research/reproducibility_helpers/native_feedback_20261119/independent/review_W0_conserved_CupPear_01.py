"""Independent arithmetic replay of one frozen W0 conservative-link control.

Reuse the previously independently reviewed feature/target intake. Never import
the control producer, refit its direction, or interpret input leaders as choices.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0, str(R))
import numpy as np


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def checked(receipt):
    actual = pin(receipt['path'])
    assert actual['sha256'] == receipt['sha256'], ('Changed bound input', receipt['path'])
    return Path(receipt['path'])


def independent_transfer(base, phi, direction):
    if base.dtype != np.float64 or phi.dtype != np.float64 or direction.dtype != np.float64:
        raise ValueError('Float64 required')
    if base.shape != phi.shape[:-1]+(4,) or phi.shape[-1] != len(direction):
        raise ValueError('Class/feature/time alignment changed')
    if not (np.isfinite(base).all() and np.isfinite(phi).all() and np.isfinite(direction).all()) or (base < 0).any():
        raise ValueError('Finite nonnegative base required')
    # Scalar high-accuracy summation is independent of the producer's BLAS dot.
    dot = np.fromiter((math.fsum(float(x)*float(y) for x,y in zip(row,direction))
                       for row in phi.reshape(-1,phi.shape[-1])), dtype=np.float64,
                      count=int(np.prod(phi.shape[:-1]))).reshape(phi.shape[:-1])
    transfer = np.minimum(np.maximum(dot,-base[...,2]),base[...,3])
    result = np.stack((base[...,0],base[...,1],base[...,2]+transfer,base[...,3]-transfer),axis=-1)
    return result


def check_payload(base, candidate, expected, tolerance):
    assert candidate.shape == base.shape == expected.shape
    assert candidate.dtype == np.float64 and np.isfinite(candidate).all() and np.min(candidate) >= 0
    assert np.array_equal(candidate[...,:2],base[...,:2]), 'Car/Cow input changed'
    replay_error = float(np.max(np.abs(candidate-expected)))
    pair_error = float(np.max(np.abs(candidate[...,2]+candidate[...,3]-base[...,2]-base[...,3])))
    total_error = float(np.max(np.abs(np.sum(candidate,axis=-1)-np.sum(base,axis=-1))))
    assert max(replay_error,pair_error,total_error) <= tolerance
    return dict(replay_error=replay_error,pair_error=pair_error,total_error=total_error)


def leaders(values):
    order = np.argsort(values,axis=1,kind='stable')
    top, second = order[:,-1], order[:,-2]
    gap = values[np.arange(len(values)),top] - values[np.arange(len(values)),second]
    return np.where(gap > 1e-12,top,-1)


def main(registration):
    reg = read(registration)
    assert pin(__file__)['sha256'] == reg['source']['sha256']
    for receipt in reg['pins']:
        checked(receipt)
    producer = read(checked(reg['producer_registration']))
    report = read(checked(reg['producer_report']))
    assert report['registration']['sha256'] == reg['producer_registration']['sha256']
    assert report['source'] == producer['source']
    assert producer['method']['fit_existing_weights_again'] is False
    assert report['old_weights_refit'] is False and report['no_new_fits'] is True
    assert report['no_API'] is True and report['no_new_native_run'] is True
    cpu,wall = time.process_time(),time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        intake_path = checked(producer['verified_intake_source'])
        spec = importlib.util.spec_from_file_location('_verified_W0_intake_for_independent_conservative_review',intake_path)
        intake = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(intake)
        prior = read(checked(producer['prior_registration']))
        data = intake.intake(prior)  # Data/provenance only: no ridge or fit call.
        prior_review = read(checked(producer['prior_independent_review']))
        assert prior_review['status'] == 'passed' and prior_review['qualified_source_folds'] == 4
        direction = read(checked(producer['frozen_direction']))
        a = np.array(direction['a'],dtype=np.float64)
        phi,base,y = data['phi'],data['original'],data['y']
        assert phi.shape == (720,30,256) and base.shape == (720,30,4) and a.shape == (256,)
        expected = independent_transfer(base,phi,a)
        candidate_pin = report['candidate_evidence']
        candidate = np.load(checked(candidate_pin),allow_pickle=False)
        errors = check_payload(base,candidate,expected,reg['absolute_tolerance'])
        assert errors['pair_error'] == report['maximum_pair_mass_error']
        assert errors['total_error'] == report['maximum_total_mass_error']
        assert float(np.max(np.abs(expected-base))) <= direction['bound']['whole_action_actual']+reg['absolute_tolerance']
        empty = independent_transfer(np.zeros((2,30,4)),np.ones((2,30,256)),a)
        assert np.array_equal(empty,np.zeros_like(empty))
        changed = np.array(phi[:2],copy=True);changed[:,10:] += 1.
        changed_base = np.array(base[:2],copy=True);changed_base[:,10:] += .1
        prefix = independent_transfer(changed_base,changed,a)
        assert np.array_equal(prefix[:,:10],expected[:2,:10])
        old_edges = np.array([round(500+i*10000/30) for i in range(31)],dtype=np.int64)
        new_edges = np.array([round(500+i*5000/30) for i in range(31)],dtype=np.int64)
        old_widths,new_widths = np.diff(old_edges),np.diff(new_edges)
        assert old_widths.sum()==10000 and new_widths.sum()==5000
        gain = data['gain']
        scheduled = candidate*gain*(old_widths/new_widths)[None,:,None]
        assert float(scheduled.max())*.0001 < 1.
        assert abs(float(scheduled.max())-report['maximum_scheduled_rate_Hz']) <= reg['absolute_tolerance']
        early = lambda e: np.sum(e[:,:6]*old_widths[None,:6,None],axis=1)*(gain/new_widths[:6].sum())
        before,after = early(base),early(expected)
        lb,la = leaders(before),leaders(after)
        metadata = data['target']['image_metadata']
        labels = np.array([metadata[str(i)][2] for i in range(720)])
        noise = np.array([metadata[str(i)][1] for i in range(720)])
        requested = y != 0
        focal = requested & ((labels==2)|(labels==3)) & (np.abs(noise-.92)<1e-12)
        recipient = np.select([y>0,y<0],[2,3],default=-1)
        useful = int(np.sum(focal & (la==recipient) & (lb!=recipient)))
        signed_effect = y*((after[:,2]-after[:,3])-(before[:,2]-before[:,3]))
        counts = dict(correct=int(np.sum(requested & (signed_effect>1e-12))),
                      wrong=int(np.sum(requested & (signed_effect < -1e-12))),
                      unchanged=int(np.sum(requested & (np.abs(signed_effect)<=1e-12))))
        cow = dict(reference=int(np.sum(lb==1)),conserved_link=int(np.sum(la==1)))
        assert cow == report['early_Cow_input_leaders']
        assert counts == report['early_requested_transfer_direction']
        assert int(np.sum(focal)) == report['focal_CupPear92_requested_images']
        assert useful == report['focal_new_input_leaders_toward_needed_human_option']
        assert int(np.sum(lb!=la)) == report['early_all_input_leader_changes']
        assert int(np.sum(y==0)) == report['zero_targets']
        assert data['coverage']['human_rows']==report['human_rows']==14324
        assert report['full_images']==720 and report['all720_including_zero_targets_retained'] is True
        assert data['record']['static_q95']==report['static_clean_TRAIN_q95_unchanged']
        assert gain == report['native_gain_hz_unchanged']
        screen = cow['conserved_link']<=cow['reference'] and useful>=1 and counts['correct']>counts['wrong']
        assert bool(screen) == report['opportunity_screen_passed']
        assert report['status'] == ('opportunity_screen_passed_not_native_validated' if screen else 'closed_negative_for_this_frozen_direction_and_link')
        out = Path(reg['output']);out.mkdir(exist_ok=False)
        elapsed_cpu, elapsed_wall = time.process_time()-cpu, time.monotonic()-wall
        result = dict(schema='independent_W0_conservative_link_review_v1',status='passed',
            created_at=datetime.now(timezone.utc).isoformat(),registration=pin(registration),
            producer_registration=reg['producer_registration'],producer_report=reg['producer_report'],
            candidate_evidence=candidate_pin,independent_scalar_replay=errors,
            reused_intake_provenance=producer['prior_independent_review'],
            full_images=720,human_rows=14324,zero_targets=int(np.sum(y==0)),
            early_Cow_input_leaders=cow,requested_direction=counts,
            focal_images=int(np.sum(focal)),new_focal_helpful_input_leaders=useful,
            input_leader_changes=int(np.sum(lb!=la)),opportunity_screen_passed=bool(screen),
            interpretation='Mass conservation does not prevent more Cow input leaders: unchanged Cow can overtake the reduced Cup/Pear peak. Prior total-drive-loss association is not a necessary cause. This is an input-level control, not measured native accuracy or a proof that all feature-dependent links fail.',
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=elapsed_cpu,wall_seconds=elapsed_wall,
            cumulative_local_control_review_CPU_seconds=report['process_CPU_seconds']+elapsed_cpu,
            all_previous_costs_preserved=True)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as stream:
            json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),status='passed',screen=bool(screen),
                          cow=cow,focal_helpful=useful,CPU_seconds=result['process_CPU_seconds'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True)
    main(parser.parse_args().registration)
