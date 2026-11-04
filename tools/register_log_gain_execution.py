"""Seal verified preparation/private sources and one finite three-job controller."""
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.log_gain_native_api import read,bind,sha,BASE,DESIGN
from tools.kaggle_parallel_vision import write_json
from tools.kaggle_account_quota import query


def register(work):
    work=Path(work).resolve();prep=read(work/'preparation.json');jobs=prep['jobs_manifest'];manifest=read(jobs['path'])
    proof=work/'independent_input_preflight_02.json';pre=read(proof)
    path=ROOT/'research/LOG_GAIN_EXECUTION_20261104_v30.json'
    if path.exists():raise FileExistsError('Preserve execution record; reconcile unknown/live states')
    if (pre['status']!='verified_not_submitted' or pre['jobs_manifest']!=jobs or pre['registration']!=bind(DESIGN)
            or pre['planned_actual_paths']!=2880 or len(manifest['jobs'])!=3):
        raise ValueError('Exact full native input proof required')
    uploader=read(work/'source_upload_controller.json')
    if uploader['status']!='ready':raise ValueError('Source uploader is not finished and reconciled')
    journals=[]
    for job in manifest['jobs']:
        p=work/'source_uploads'/(job['job']+'.json');value=read(p)
        if value['status']!='ready_private_v1' or value['ref']!=job['bundle_input']['ref'] or value['bundle_sha256']!=job['bundle_sha256']:
            raise ValueError('Exact owned private source v1 required')
        journals.append(bind(p))
    with ThreadPoolExecutor(max_workers=3) as pool:
        quotas=dict(pool.map(lambda j:(j['account'],query(j['account'],j['profile'])),manifest['jobs']))
    if any(q['status']!='available' or q['remaining_hours']<1.5 for q in quotas.values()):raise ValueError('Actual account quota insufficient')
    qp=work/'quota_before_dispatch_01.json';write_json(qp,quotas)
    sources=['tools/monitor_log_gain_confirmation.py','tools/collect_log_gain_confirmation.py',
        'tools/log_gain_native_api.py','tools/log_gain_native_sources.py','tools/log_gain_execution_sources.py',
        'tools/verify_log_gain_submission.py','tools/preflight_log_gain_confirmation_fp02.py',
        'tools/register_log_gain_execution.py','behavioral/research/log_gain_confirmation_plan.py',
        'behavioral/research/log_gain_confirmation_validation.py','tools/backup_vision_outputs.py']
    result=dict(schema='registered_locked_K3_log_gain_confirmation_execution_v30',status='ready_for_single_exact_submission',
        recorded_at=datetime.now(timezone.utc).isoformat(),run_id=manifest['run_id'],jobs_manifest=jobs,registration=bind(DESIGN),
        preflight=bind(proof),float64_host_check_repair=bind(ROOT/'research/LOG_GAIN_PREFLIGHT_FLOAT_REPAIR_20261104_v30.json'),
        source_upload_journals=journals,quota=bind(qp),source_sha256={n:sha(ROOT/n) for n in sources},
        subset_manifests={'population':jobs},input_weight_backup_root=prep['input_weight_backup_root'],planned_actual_paths=2880,
        source0_TRAIN_only=True,no_new_parameter_fit=True,locked_alpha=1.,reference_and_mean_control_required=True,
        one_finite_controller=True,recurring_scheduler='paused',max_local_fitters=2,
        prior_GPU_costs=read(DESIGN)['prior_GPU_costs'],prior_numeric_costs=bind(BASE/'log_gain_local_costs_01.json'),
        raw_humans_uploaded=False,new_observer_fits=0,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(path,result);return result


if __name__=='__main__':
    r=register(sys.argv[1]);print(json.dumps(dict(status=r['status'],actual_paths=r['planned_actual_paths'])))
