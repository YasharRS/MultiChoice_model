"""Register one native background-drive block after closed input branches."""
from datetime import datetime,timezone
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.record_input_reliability_review import BASE,binding,read,save_new,sha


def main():
    path=ROOT/'research/BACKGROUND_DRIVE_CONTROL_20261102.json'
    if path.exists():raise FileExistsError('Preserve the original prospective registration')
    review=ROOT/'research/INPUT_RELIABILITY_REVIEW_20261102.json'
    coverage=ROOT/'research/CURRENT_INTRINSIC_COVERAGE_20261102.json'
    probe=BASE/'background_drive_CPU_probe_01/report.json'
    p=read(probe);c=read(coverage)
    assert read(review)['status']=='reviewed_not_accepted_branch_closed'
    assert c['status']=='reviewed_current_background_drive_not_yet_varied'
    assert p['status']=='passed_short_CPU_source_statistics_only' and not p['GPU_qualified']
    for name,digest in p['source_hashes'].items():assert sha(ROOT/name)==digest
    for task in p['tasks'].values():assert sha(task['artifact']['path'])==task['artifact']['sha256']
    budget=BASE/'input_reliability_fit_01/outer_ledger.json';ledger=read(budget)
    assert ledger['status']=='complete' and min(ledger['retained_local_fit_seconds'].values())>35.
    definition=dict(schema='registered_native_background_drive_control_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),status='registered_GPU_implementation_pending',
        goal='Improve original class/noise pooled human choice distributions and means through actual full-Wang dynamics, without hiding choice errors in report calibration.',
        trigger_review=binding(review),current_identity_coverage=binding(coverage),short_CPU_probe=binding(probe),
        hypothesis='The current high-repeat model is overly stable and often commits early. A small change in native background operating point may alter competition and weak-input variability. The coefficient changes mean drive and native variance together; no pure noise-variance interpretation is claimed.',
        distinction='Earlier six-parameter background searches used older SNN/checkpoint identities. This is one new current-identity factor, not a restart of that old grid and not another external sensory-noise sigma.',
        parameter_order=['background_scale'],candidate_values=[.975,1.025],cached_reference_value=1.,
        background_sources_Hz={'selective_excitatory':'2392 * background_scale',
            'nonselective_excitatory':'2400 * background_scale','inhibitory':'2400 * background_scale'},
        parameters_shared_across_classes_noise_and_neurons_except_original_source_rates=True,
        fixed=['current trained Conv1-3 checkpoint and gray preprocessing','frozen causal-kernel mapping and visualTRAINq95',
            'all30 temporal bins','gain16(K3)/gain8(K4),contrast1,50-1050ms evidence window',
            '20 independent full2000-neuron circuits/device,1600E+400I,selective pools240',
            'w_plus1.6,inhibition1,tauNMDA100ms,selective_recurrence1,excitatorytau20ms',
            'dt.1ms,Euler,float64,NMDA nonlinearity,delays,refractory behavior',
            '20Hz/50mscausal/50msdwell with original task gate'],
        native_design=dict(tasks={'3class':540,'4class':720},settings_per_task=2,native_repeats_per_new_setting=1,
            planned_new_image_paths=2520,all_noisy_presented_images=True,
            controls_per_setting='20 three-second no-sensory circuits plus the original20 equal/rotating-preferred controls',
            control_eligibility='At most1/20 background crossings under the fixed task policy; nominal preferred response must remain eligible, otherwise the candidate is excluded.',
            reference='Exact cached current-reference repeat0 and one separately bound unchanged input/spike anchor; no historical wrong-identity paths.',
            streams='Keep reference seed/physical slots across candidates; record common-random-stream reuse. Technical replays are not data or extra repetitions.',
            actual_parameter_proof='Capture actual E/I background rate arrays passed to standalone CUDA for every canonical batch; independently check original2392/2400 geometry and source rates.',
            GPU_qualification='Per-device original full-neuron CPU/CUDA and actual concurrent-spike gates, exact old reference anchor, source/slot/noise verification and rate argument checks. Short CPU probe alone is insufficient.',
            allocation={'3class':'yasharrs','4class':'yasharrshahir/personal'},required_physical_GPUs_per_notebook=2,
            maximum_new_notebooks=2,automatic_retry=False,CPU_fallback=False),
        human_selection=dict(protocol=binding(BASE/'protocol_01.json'),all_original_source_and_subject_folds=True,
            gate='OwnTRAIN only: >=5% lower choiceJSD in >=3/5 balanced source blocks, no worse pooled choiceJSD/accuracyMAE within.001; technical failures excluded. Keep reference on ties.',
            initial_report_layer='Reuse the exact already fitted ownTRAIN reference observation mappings, for both histogram and parametric arms; no new observer fitting. This holds report flexibility constant while testing neural parameter changes.',
            final_selection='Among eligible ownTRAIN points require strictly lower joint error with all choice guards; held outcomes never nominate. Report every endpoint and comparison to noimage separately.',
            local_budget_source=binding(budget),retained_seconds=ledger['retained_local_fit_seconds'],
            final_calibration_reserve_seconds_per_task=35.,maximum_workers=2,threads_per_worker=1,
            timing_rule='Register source-bound scoring code and cost feasibility before running any local optimization; charge full worker wall time including loading. Do not exceed carried allowance or consume the final reserve.',
            raw_human_data_uploaded=False),
        stop_rule='No automatic expansion if neither point qualifies or validation does not improve. No new full six-dimensional or Cartesian search. Apply the existing two-round<5% branch rule; no retrospective margin changes.',
        preservation='Fresh independent code/caches/job identities; preserve all published outputs, frozen inputs, source and parameter arrays with SHA256. Forecast disk and actual account quota before submission.',
        budget='User removal of old GPU caps remains in force, all previous failed/successful attempts stay charged, actual Kaggle limits and300s save reserve apply. Local numerical allowance is not reset.',
        human_fit_accepted=False,final_R10_confirmation=False,new_SNN_training=False,
        new_GPU_jobs_at_registration=0,new_human_fits_at_registration=0,goal_complete=False,
        initial_probe_environment_note='The vision-only local interpreter lacked Brian2 before any simulation; the existing wang_runtime was then used. No remote retry or neural-data duplication occurred.')
    save_new(path,definition)
    print(path)


if __name__=='__main__':main()
