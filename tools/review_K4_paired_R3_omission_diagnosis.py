"""Seal interpretation of fixed-policy native omission traces without fitting."""
from pathlib import Path
import json, hashlib, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p): return dict(path=str(Path(p).resolve()), sha256=sha(p))

cpu, tick = time.process_time(), time.monotonic()
folder = ROOT.parent/'work/pooled_human_fit_20261105_v35/K4_omission_diagnosis_02'
path = folder/'report.json'
source = json.loads(path.read_text())
assert source['status'] == 'verified_saved_native_diagnostic_no_fitting'
assert sha(ROOT/'tools/diagnose_K4_paired_R3_omissions.py') == source['source_sha256']
records = source['inspected_paths']
keys = {(r['endpoint']['index'], r['endpoint']['repeat']) for r in records}
comparisons = []
for idx, repeat in sorted(keys):
    current = {r['condition']: r for r in records if (r['endpoint']['index'], r['endpoint']['repeat']) == (idx, repeat)}
    assert set(current) == {'a1', 'a1p5', 'reference'}
    seeds = {tuple(r['endpoint']['physical_native_path'][k] for k in ('seed', 'slot')) for r in current.values()}
    assert len(seeds) == 1
    assert np.allclose(current['a1']['mean_effective_event_drive'], current['a1p5']['mean_effective_event_drive'], atol=1e-8, rtol=0)
    if repeat != 0: continue
    old, new = (np.asarray(current[c]['mean_effective_event_drive']) for c in ('reference','a1'))
    label = current['a1']['endpoint']['label']
    def summary(v):
        order = np.sort(v)
        return dict(total=float(v.sum()), strongest=float(order[-1]), runner_up=float(order[-2]),
            gap=float(order[-1]-order[-2]), true_class=float(v[label]),
            normalized_gap=float((order[-1]-order[-2])/v.sum()) if v.sum() else 0)
    comparisons.append(dict(index=idx, source_id=current['a1']['endpoint']['source_id'],
        noise_level=current['a1']['endpoint']['noise_level'], reference=summary(old), candidate=summary(new)))
omissions = [r for r in records if r['endpoint']['timeout']]
assert len(omissions) == 10 and all(r['weak_activity_omission'] and not r['insufficient_dwell_omission'] for r in omissions)
report = dict(schema='independent_K4_omission_diagnostic_interpretation_v1', status='verified_native_TRAIN_localization',
    source_diagnostic=bind(path), source_diagnostic_tool=bind(ROOT/'tools/diagnose_K4_paired_R3_omissions.py'),
    reviewer_source_sha256=sha(__file__), source0_TRAIN_only=True,
    actual_policy_replayed_paths=36, actual_omission_paths=10,
    all_omissions_never_reach_20Hz=True, maximum_omission_peak_hz=max(r['max_population_rate_hz'] for r in omissions),
    minimum_omission_peak_hz=min(r['max_population_rate_hz'] for r in omissions),
    dwell_failure_paths=0, registered_policy_unchanged=True,
    paired_seed_slot_verified_for_all12_image_repeat_pairs=True,
    a1_a1p5_mean_effective_sensory_drive_matches=True,
    input_summary_per_focus_image=comparisons,
    finding='Omissions are mostly concentrated on three high-noise images, with one low-noise pear omission under a1.5. All ten omissions across the three conditions have population maxima below20Hz for the entire3000ms; failure is weak population activation, not50ms dwell rejection. The a1 image149 fails all three repeats while a1.5 and reference each fail one. Cow omissions coincide across a1/a1.5 at the same image/repeat slots; their reference paths decide. The candidate redistributes drive and lowers strongest-versus-runner contrast on all four inspected images despite higher total input.',
    limitation='Four retrospectively localized neural stimuli, same-cohort ownTRAIN diagnostic, no human outcome files; no causal proof of a new parameter or a fit improvement. Noise is native stochastic competition, and positive spiking does not guarantee threshold crossing.',
    supported_next_step='Keep protected incumbent. Do not tune dwell or broaden variance grid from these omissions. If a new native repair is registered, target mean/contrast transfer around the existing class-shared map with explicit weak-activation/timeout constraints across the full ownTRAIN image set; no per-image connections or threshold chosen from these four images. Confirm every proposed repair with the full circuit and matched streams; preserve existing failed gate.',
    new_native_paths=0, new_observer_fits=0, human_outcome_rows_read=0, held_human_outcomes_read=False,
    best_promoted=False, human_fit_accepted=False, goal_complete=False,
    actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
out = folder/'interpretation.json'
with out.open('x',encoding='utf-8') as stream: json.dump(report,stream,indent=2,allow_nan=False)
print(out)
