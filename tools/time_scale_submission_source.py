"""Retain official exact-source/version audit; specialize only manifest scope."""
import ast
from pathlib import Path

STAGE_JOBS='''def stage_jobs(manifest):
    from behavioral.research.bounded_time_scale_plan import BACKEND,POINTS,HEAD,dispatch
    jobs=manifest['jobs']
    if len(jobs)!=3 or {j['account'] for j in jobs}!={'yasharrs','yshahir','aahm18766'}:
        raise ValueError('Three separately owned K3 intrinsic notebooks required')
    points=[]
    for job in jobs:
        if (job['tasks']!=['3class'] or job.get('current_Wang_time_scale_v29') is not True
                or job.get('recurrent_fitting') is not True or job.get('human_supervised_connector') is not True
                or job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
                or any(job.get(n) is not False for n in ('current_native_aware_coupling_v29','current_incumbent_Wang_transfer_v29',
                    'current_native_critic_Wang_GP_v29','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29','snn_training','human_data_uploaded'))
                or job['coupling_capsule']['actual_head_sha256']!=HEAD
                or job['profile']!=job['account']
                or job['expected_checkpoint_sha256']['3class']!='616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966'):
            raise ValueError('Explicit qualified fixed head/full-Wang intrinsic study required')
        dispatch(job['native_plan'])
        points.extend(job['native_plan']['time_scale_point_ids'])
    if len(points)!=4 or set(points)!=set(POINTS):raise ValueError('Exactly four preregistered points required')
    return jobs
'''


def derive(root):
    raw=(Path(root)/'tools/verify_native_aware_submission.py').read_text(encoding='utf-8-sig')
    tree=ast.parse(raw)
    before=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage_jobs')
    out=raw.replace(ast.get_source_segment(raw,before),STAGE_JOBS.rstrip())
    old=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify')
    new=next(n for n in ast.parse(out).body if isinstance(n,ast.FunctionDef) and n.name=='verify')
    if ast.dump(old,include_attributes=False)!=ast.dump(new,include_attributes=False):
        raise ValueError('Official fingerprint/version/privacy audit changed')
    return out.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    with (root/'tools/verify_bounded_time_scale_submission.py').open('xb') as stream:stream.write(derive(root))
