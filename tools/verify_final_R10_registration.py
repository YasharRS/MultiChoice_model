"""Verify portable final acceptance metadata and curated evidence hashes."""
from pathlib import Path
import hashlib, json
P=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
joint=read(P/'research/CURRENT_FINAL_FITS.json')
three=read(P/joint['current_task_records']['3class'])
four=read(P/joint['current_task_records']['4class'])
assert joint['formal_final_fit_accepted'] is True and joint['overall_project_fit_accepted'] is True
assert joint['accepted_task']=={'3class':True,'4class':True}
assert joint['original_strict_policy_accepted_task']=={'3class':False,'4class':True}
assert joint['original_strict_policy_project_accepted'] is False
assert three['original_strict_policy_fit_accepted'] is False
assert three['all_registered_reader_guards_pass'] is False
assert three['all_repeats_retained'] is True
assert (three['actual_repeats'],three['native_trials'])==(10,5400)
assert (four['actual_repeats'],four['native_trials'])==(10,7200)
study=P/three['study_path']
decision=read(P/three['acceptance_decision'])
assert decision['formal_final_fit_accepted'] is True and decision['approval_after_outcome_inspection'] is True
assert decision['original_strict_policy_fit_accepted'] is False
exception=decision['exception']
assert exception['observed_defined']==395 and exception['denominator']==418
assert exception['original_minimum_defined']==398 and exception['shortfall_cases']==3
assert exception['original_required_fraction']==.95 and exception['general_threshold_or_future_run_policy_changed'] is False
manifest=read(study/'source_manifest.json')
for row in manifest['files']:
    path=P/row['packed']
    assert sha(path)==row['sha256'] and path.stat().st_size==row['bytes'],row['packed']
    assert path.suffix.lower() not in ['.csv','.mat','.npz','.npy'],path
pointer=read(P/'research/CURRENT_FILTERED_NATIVE_WANG_GOAL.json')
assert sha(P/pointer['goal']['path'])==pointer['goal']['sha256']==manifest['unchanged_policy_sha256']
assert sha(P/joint['source_manifest'])==joint['source_manifest_sha256']
assert read(study/'FINAL_REVIEW.json')['point_metrics']==three['point_metrics']
assert not manifest['raw_participant_records'] and not manifest['raw_native_arrays']
print(json.dumps(dict(status='passed',curated_source_files=len(manifest['files']),
    accepted_task=joint['accepted_task'],original_policy_accepted_task=joint['original_strict_policy_accepted_task'],
    new_fits=0,new_simulations=0),indent=2))
