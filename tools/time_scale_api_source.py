"""Keep API orchestration stdlib-only; numerical preflight remains unchanged."""
import ast
from pathlib import Path

API_STAGE='''def stage_jobs(manifest):
    # This interpreter intentionally has no numerical fitting dependencies.
    # Full numerical plan reconstruction is separately SHA-bound in preflight.
    from copy import deepcopy
    import hashlib
    BACKEND='two_gpu_qualified_head_Wang_time_scale_v29'
    POINTS={'E15':(15.,100.),'E30':(30.,100.),'N75':(20.,75.),'N150':(20.,150.)}
    HEAD='80dac5c591ea3201765031cd3f090da826952cc6c764b9999ab938924a483405'
    jobs=manifest['jobs'];points=[]
    if len(jobs)!=3 or {j['account'] for j in jobs}!={'yasharrs','yshahir','aahm18766'}:
        raise ValueError('Three separately owned K3 intrinsic notebooks required')
    for job in jobs:
        if (job['tasks']!=['3class'] or job.get('current_Wang_time_scale_v29') is not True
                or job.get('recurrent_fitting') is not True or job.get('human_supervised_connector') is not True
                or job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
                or any(job.get(n) is not False for n in ('current_native_aware_coupling_v29','current_incumbent_Wang_transfer_v29',
                    'current_native_critic_Wang_GP_v29','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29','snn_training','human_data_uploaded'))
                or job['coupling_capsule']['actual_head_sha256']!=HEAD or job['profile']!=job['account']
                or job['expected_checkpoint_sha256']['3class']!='616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966'):
            raise ValueError('Explicit qualified fixed head/full-Wang intrinsic study required')
        plan=deepcopy(job['native_plan']);claimed=plan.pop('plan_sha256')
        actual=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if actual!=claimed or plan['native_execution']!=BACKEND or plan['neural_seed']!=2026110201:
            raise ValueError('Bound canonical physical plan or seed changed')
        ids=plan['time_scale_point_ids'];base=plan['fixed_link_candidate']
        if base['mapping_sha256']!=HEAD or base['gain']!=16. or base['contrast']!=.25 or base['window_ms']!=1000.:
            raise ValueError('Frozen qualified input changed')
        expected=[]
        for point in ids:
            if point not in POINTS:raise ValueError('Unregistered intrinsic point')
            c=deepcopy(base);tau,nmda=POINTS[point]
            c['id']='time-K3-source0-'+point
            c['circuit'].update(excitatory_tau_ms=tau,tau_nmda_ms=nmda)
            expected.append(c)
        if (plan['candidates']!=expected or not 1<=len(ids)<=2
                or plan['coverage']['native_data_paths']!=405*len(ids)):
            raise ValueError('Bound candidate parameter vector or coverage changed')
        points.extend(ids)
    if len(points)!=4 or set(points)!=set(POINTS):raise ValueError('Exactly four preregistered points required')
    return jobs
'''


def derive_audit(root):
    raw=(Path(root)/'tools/verify_bounded_time_scale_submission.py').read_text(encoding='utf-8-sig')
    before=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='stage_jobs')
    out=raw.replace(ast.get_source_segment(raw,before),API_STAGE.rstrip())
    for name in ('verify',):
        a=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name)
        b=next(n for n in ast.parse(out).body if isinstance(n,ast.FunctionDef) and n.name==name)
        if ast.dump(a,include_attributes=False)!=ast.dump(b,include_attributes=False):raise ValueError('Official API verification changed')
    return out.encode('utf-8')


def derive_controller(root):
    raw=(Path(root)/'tools/run_bounded_time_scale_stage.py').read_text(encoding='utf-8-sig')
    routes=(('tools.verify_bounded_time_scale_submission','tools.verify_bounded_time_scale_submission_api01'),
        ('tools/verify_bounded_time_scale_submission.py','tools/verify_bounded_time_scale_submission_api01.py'),
        ('tools/run_bounded_time_scale_stage.py','tools/run_bounded_time_scale_stage_api01.py'))
    out=raw
    for a,b in routes:out=out.replace(a,b)
    reverse=out
    for a,b in reversed(routes):reverse=reverse.replace(b,a)
    if ast.dump(ast.parse(reverse),include_attributes=False)!=ast.dump(ast.parse(raw),include_attributes=False):
        raise ValueError('A numerical/worker/watchdog/submission rule changed')
    return out.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for name,fn in (('verify_bounded_time_scale_submission_api01.py',derive_audit),('run_bounded_time_scale_stage_api01.py',derive_controller)):
        with (root/'tools'/name).open('xb') as stream:stream.write(fn(root))
