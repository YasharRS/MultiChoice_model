"""Freeze prelaunch proofs and unique finite-control sources; no submission."""
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import read,bind,sha,BASE,DESIGN
from tools.kaggle_parallel_vision import write_json
from tools.kaggle_account_quota import query


def register():
    run='goal30-population-gain-20261104t141500z'
    work=ROOT.parent/'work/kaggle_parallel_vision'/run
    jobs=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    manifest=read(jobs);preflight=work/'independent_input_preflight_01.json'
    proof=read(preflight);design=read(DESIGN)
    if proof['status']!='verified_not_submitted' or proof['jobs_manifest']!=bind(jobs) or proof['registration']!=bind(DESIGN):
        raise ValueError('Exact independent scientific preflight required')
    for name,h in design['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered producer source changed')
    journal=[]
    for job in manifest['jobs']:
        path=work/'source_uploads'/(job['job']+'.json');value=read(path)
        if value['status']!='ready_private_v1' or value['ref']!=job['bundle_input']['ref'] or value['bundle_sha256']!=job['bundle_sha256']:
            raise ValueError('Every exact owned private source must be independently visible v1')
        journal.append(bind(path))
    reconcile=work/'source_upload_reconciliation_01.json'
    if reconcile.exists():raise FileExistsError('Preserve source upload reconciliation')
    write_json(reconcile,dict(status='all_six_exact_owned_private_v1_ready',journals=journal,
        prior_wrapper=bind(work/'source_upload_controller.json'),
        recovered_unknown_creation_accounts=['aahm18766','ibrainbytes'],
        cause='Metadata create HTTP errors left unknown outcomes. Existing uploader independently queried exactref plus complete authenticated owned-dataset listing before one reconciled absent creation.',
        unknown_journals_preserved=True,no_duplicate_versions=True,no_notebook_retry=True))
    with ThreadPoolExecutor(max_workers=6) as pool:
        q=dict(pool.map(lambda job:(job['account'],query(job['account'],job['profile'])),manifest['jobs']))
    for row in q.values():
        if row['status']!='available' or row['remaining_hours']<1.5:raise ValueError('Actual quota insufficient for conservative native allowance')
    qp=work/'quota_before_dispatch_01.json';write_json(qp,q)
    cache=BASE/'population_gain_cache_audit_01.json';audit=read(cache)
    if audit['unreadable']:raise ValueError('Prior-cache metadata could not be read')
    # Same fixed head/contrast/window is necessary for reuse. All audited matches
    # have the original reference gain; no proposed fractional component exists.
    if any(row['effective_gain']!=(16. if row['task']=='3class' else 8.) for row in audit['matches']):
        raise ValueError('Inspect/reuse matching prior gain component before submission')
    names=['tools/monitor_population_gain.py','tools/collect_population_gain.py',
           'tools/population_gain_api.py','tools/population_gain_execution_sources.py',
           'tools/verify_population_gain_submission.py','tools/preflight_population_gain.py',
           'tools/register_population_gain_execution.py','behavioral/research/population_gain_plan.py',
           'behavioral/research/population_gain_validation.py','tools/backup_vision_outputs.py']
    path=ROOT/'research/POPULATION_COMMON_GAIN_EXECUTION_20261104_v30.json'
    if path.exists():raise FileExistsError('Preserve finite execution registration')
    result=dict(schema='registered_six_account_persistent_gain_component_execution_v30',status='ready_for_single_exact_submission',
        recorded_at=datetime.now(timezone.utc).isoformat(),run_id=run,jobs_manifest=bind(jobs),registration=bind(DESIGN),
        preflight=bind(preflight),private_source_reconciliation=bind(reconcile),quota=bind(qp),prior_cache_metadata=bind(cache),
        subset_manifests={'population':bind(jobs)},input_weight_backup_root=read(work/'preparation.json')['input_weight_backup_root'],
        source_sha256={name:sha(ROOT/name) for name in names},planned_actual_paths=3150,
        actual_neural_repeats_per_image_per_component=3,population_marginalization_does_not_add_trials=True,
        prior_costs=design['prior_costs'],max_local_fitters=2,recurring_scheduler='paused',
        one_finite_controller=True,new_observer_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(path,result)
    return result


if __name__=='__main__':
    value=register();print(json.dumps(dict(status=value['status'],actual_paths=value['planned_actual_paths'])))
