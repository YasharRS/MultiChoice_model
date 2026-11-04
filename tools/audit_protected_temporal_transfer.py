"""OwnTRAIN localization of exact protected evidence -> native decision transfer.

All six prefixes are diagnostics, never a selected input or fitted decoder.
Normalized evidence is a CPU descriptive control and never enters Wang.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from tools.protected_kinetic_api import read, bind, sha, BASE
from tools.screen_protected_kinetic_choices import inputs, bound
from bridge.incumbent_wang_capsule import EvidenceCapsule, HEAD_SHA256
from behavioral.research.pooled_observation import make_target
from behavioral.research.population_gain_fit import metrics, objective
from tools.kaggle_parallel_vision import write_json

REG = ROOT/'research/PROTECTED_TEMPORAL_TRANSFER_AUDIT_20261104_v30.json'
RUN = ROOT.parent/'work/kaggle_parallel_vision/goal30-protected-N120-images-20261104t174900z'
PREFIXES = (5, 10, 15, 20, 25, 30)


def register():
    if REG.exists(): raise FileExistsError('Preserve prospective audit')
    result = dict(schema='prospective_exact_protected_temporal_transfer_audit_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(), status='registered_before_transfer_measurement',
        native_bank=bind(RUN/'verified_images_01/comparison.json'),
        choice_screen=bind(RUN/'ownTRAIN_choices_01.json'),
        choice_review=bind(RUN/'ownTRAIN_choice_review_01.json'),
        negative_result=bind(ROOT/'research/PROTECTED_KINETIC_IMAGE_RESULT_20261104_v30.json'),
        prefixes=list(PREFIXES), actual_head=HEAD_SHA256,
        question='Does exact9506 temporal evidence remain informative while the native circuit/readout commits at its availability floor? Report evidence ambiguity, cumulative-input winner changes and actual decisions separately.',
        scope='Original source0 ownTRAIN pilot,135 noisy images/27sources,all20people,405 actual R3 paths/model. Never read held outcomes or select a prefix/readout from this diagnostic.',
        diagnostics=['All six time-weighted prefix integrals: raw c1 and actual mean-preserving c.25; normalized-evidence expected mass and hard-argmax/tie/zero CPU controls.',
                     'Actual native L/floor fractions, input winner at decision versus full window, input/native agreement, by class/noise for reference100 andN120.'],
        fixed_clock=dict(dt_ms=.1, onset_ms=50., window_ms=1000., gate_fraction=.25, dwell_ms=50.),
        interpretation='Earliest L=.25*1000+50=300ms relative to onset. Source0TRAIN only, R3 uncertainty limited. Probability diagnostics are not neural trials or calibrated choice likelihoods. Neither rank encoding nor late evidence change alone proves a behavioral bottleneck.',
        source_sha256={p:sha(ROOT/p) for p in (
            'tools/audit_protected_temporal_transfer.py', 'tools/screen_protected_kinetic_choices.py',
            'bridge/incumbent_wang_capsule.py','bridge/human_bridge_capsule.py','bridge/schedule.py',
            'behavioral/research/gated_sustained_readout.py','behavioral/research/sustained_readout.py')},
        new_neural_paths=0, new_fits=0, held_outcomes_read=False, goal_complete=False)
    write_json(REG, result); return result


def integrate(evidence, stop_ms):
    """Exact .1ms rounded-bin overlap; includes only input before stop_ms."""
    e = np.asarray(evidence, dtype=float)
    if e.ndim != 3 or e.shape[1] != 30 or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError('Finite nonnegative ordered thirty-bin evidence required')
    t = np.asarray(stop_ms, dtype=float)
    if not np.isfinite(t).all() or np.any(t < 0) or np.any(t > 3000):
        raise ValueError('Finite actual nonnegative elapsed times required')
    if t.ndim == 0: t = np.full(e.shape[0], float(t))
    if t.shape != (e.shape[0],): raise ValueError('One clock per aligned image required')
    boundaries = np.rint(np.linspace(0., 1000., 31)/.1)*.1
    overlap = np.maximum(0., np.minimum(t[:,None], boundaries[None,1:])-boundaries[None,:-1])
    return np.einsum('ntk,nt->nk', e, overlap)


def winner(integrals):
    a = np.asarray(integrals, float)
    maxima = a.max(axis=-1); tied = (a == maxima[...,None]).sum(axis=-1) != 1
    zero = maxima == 0
    return np.where(tied|zero, -1, a.argmax(axis=-1)), tied & ~zero, zero


def evidence_matrix(integrals, samples, soft):
    """Balanced class/noise diagnostic; unresolved and zero inputs stay explicit."""
    a = np.asarray(integrals, float); k = a.shape[1]
    if a.shape[0] != len(samples): raise ValueError('Evidence/sample alignment differs')
    choice,tie,zero = winner(a); total = a.sum(axis=1)
    q = np.zeros((len(samples),k+2))
    if soft:
        np.divide(a,total[:,None],out=q[:,:k],where=total[:,None]>0)
    else:
        valid=choice>=0; q[np.flatnonzero(valid),choice[valid]]=1.
        q[tie,k]=1.
    q[zero,k+1]=1.
    groups=sorted({(float(s['noise_level']),int(s['label'])) for s in samples})
    result=np.asarray([q[[i for i,s in enumerate(samples) if (float(s['noise_level']),int(s['label']))==g]].mean(axis=0) for g in groups])
    if not np.allclose(result.sum(1),1,rtol=0,atol=1e-12): raise ValueError('Unresolved input mass lost')
    return groups,result


def native_transfer(rows, e, samples, ids):
    lookup={i:j for j,i in enumerate(ids)}
    selected=np.asarray([lookup[r['index']] for r in rows]); x=e[selected]
    latency=np.array([r['L_s'] if r['L_s'] is not None else np.nan for r in rows])*1000.
    valid=np.isfinite(latency); safe=np.where(valid,latency,1000.)
    at=integrate(x,safe); full=integrate(x,1000.)
    early,early_tie,early_zero=winner(at); final,final_tie,final_zero=winner(full)
    floor=np.isclose(latency,300.,rtol=0,atol=.05)&valid
    actual=np.array([r['choice'] for r in rows]); both=(early>=0)&(final>=0)&valid
    diagnostics=[]
    for noise,label in sorted({(s['noise_level'],s['label']) for s in samples}):
        keep=np.array([r['noise_level']==noise and r['label']==label for r in rows]); vv=keep&valid
        diagnostics.append(dict(noise_level=float(noise),label=int(label),actual_paths=int(keep.sum()),
            unique_decisions=int(vv.sum()),floor_fraction=float(floor[keep].mean()),
            median_L_ms=float(np.median(latency[vv])) if vv.any() else None,
            cumulative_input_winner_changes=int((keep&both&(early!=final)).sum()),
            native_choice_disagrees_with_full_input=int((keep&valid&(final>=0)&(actual!=final)).sum())))
    per_path=[dict(index=r['index'],repeat=r['repeat'],slot=r['slot'],source_id=r['source_id'],
        label=r['label'],noise_level=r['noise_level'],choice=r['choice'],L_s=r['L_s'],gap_hz=r['gap_hz'],
        at_availability_floor=bool(floor[j]),input_winner_at_decision=int(early[j]) if valid[j] else None,
        input_winner_full=int(final[j]),full_input_tie=bool(final_tie[j]),full_input_zero=bool(final_zero[j])) for j,r in enumerate(rows)]
    summary=dict(actual_paths=len(rows),unique_fraction=float(valid.mean()),
        minimum_L_s=float(np.nanmin(latency)/1000),floor_L_s=.3,
        floor_fraction=float(floor.mean()),L_ms_quantiles=np.nanquantile(latency,[0,.1,.25,.5,.75,.9,1]).tolist(),
        cumulative_input_winner_change_fraction=float((both&(early!=final)).sum()/both.sum()) if both.any() else None,
        native_disagrees_with_full_input_fraction=float(((actual!=final)&valid&(final>=0)).sum()/(valid&(final>=0)).sum()),
        by_condition=diagnostics)
    return summary, per_path


def run(output):
    output=Path(output).resolve()
    if output.exists(): raise FileExistsError('Preserve every diagnostic')
    cpu,tick=time.process_time(),time.monotonic();reg=read(REG)
    for p,h in reg['source_sha256'].items():
        if sha(ROOT/p)!=h: raise ValueError('Prospective diagnostic source changed: '+p)
    checked=bound(reg['choice_review']);old=bound(reg['choice_screen'])
    if checked['status']!='verified' or checked['eligible_for_matched_observers']: raise ValueError('Exact closed negative required')
    _,scope,protocol,fold,_,pilot,rows,_=inputs(reg['native_bank']['path'])
    bound(scope['original_capsule'])
    # Checkpoint comes from the actual immutable job, never from a head/basis alias.
    jobs=bound(bound(reg['native_bank'])['jobs_manifest'])
    cap=EvidenceCapsule(Path(scope['original_capsule']['path']).parent,scope['original_capsule']['sha256'],
        '3class',jobs['jobs'][0]['expected_checkpoint_sha256']['3class'])
    ids=scope['image_indices'];samples=[cap.samples['test_noisy'][i] for i in ids]
    raw=cap.arrays['source_0']['test_noisy'][ids];actual=.25*raw+.75*raw.mean(axis=2,keepdims=True)
    target=make_target(pilot,3,norms=fold['norms']);records=[]
    bounds=np.rint(np.linspace(0.,1000.,31)/.1)*.1
    for name,e in [('uncompressed_c1',raw),('actual_c025',actual)]:
        for prefix in PREFIXES:
            values=integrate(e,bounds[prefix])
            for soft in (False,True):
                groups,m=evidence_matrix(values,samples,soft)
                if groups!=target.groups: raise ValueError('Original human/model conditions differ')
                records.append(dict(evidence=name,prefix=prefix,elapsed_ms=float(bounds[prefix]),
                    diagnostic='normalized_evidence_expected_mass' if soft else 'integrated_argmax',
                    metrics=metrics(target.matrix,m,3),choice_loss=objective(target.matrix,m,3,fold['human_human_margins']),response_matrix=m.tolist()))
    summaries={};paths={}
    for name,native in rows.items(): summaries[name],paths[name]=native_transfer(native,actual,samples,ids)
    output.mkdir(parents=True)
    np.savez_compressed(output/'evidence_diagnostics.npz',image_indices=ids,raw=raw,actual=actual)
    write_json(output/'native_transfer_paths.json',paths)
    result=dict(schema='exact_protected_temporal_transfer_diagnostic_v30',status='diagnostic_complete_no_model_selection',
        registration=bind(REG),native_bank=reg['native_bank'],original_ownTRAIN_signature=old['original_TRAIN_signature'],
        pilot_TRAIN_signature=old['pilot_TRAIN_signature'],pilot_human_rows=len(pilot),images=len(ids),actual_head=HEAD_SHA256,
        classes=list(cap.classes),class_noise_groups=target.groups,human_response_matrix=target.matrix.tolist(),
        prefixes=records,native_transfer=summaries,baseline_native_metrics=old['models'],
        time_embedding=dict(window_ms=1000.,gate_fraction=.25,dwell_ms=50.,earliest_L_ms=300.),
        arrays=bind(output/'evidence_diagnostics.npz'),path_diagnostics=bind(output/'native_transfer_paths.json'),
        new_fits=0,new_neural_paths=0,new_observer_fits=0,held_outcomes_read=False,
        prefix_or_policy_selected=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        interpretation='Same source0TRAIN pilot; input-mass controls are descriptive CPU quantities,not actual Wang trials. Floor mass/late winner changes localize timing but do not prove a better readout without ownTRAIN grouped validation/nominal controls.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else run(a.output)
    print(json.dumps(dict(status=r['status'],native_transfer=r.get('native_transfer',{}))))
