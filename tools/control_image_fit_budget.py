"""Retain all local matched/gap fitting charges before the intrinsic extension."""
import math
from pathlib import Path
from behavioral.pilot.common import read,sha


def checked_budget(path,task,bank_path,output,seconds):
    if path is None:raise ValueError('Explicit retained local fitting budget required')
    path=Path(path).resolve();value=read(path);bank=read(bank_path);gap=read(bank['base_bank'])
    if (value.get('schema')!='retained_control_image_fit_budget_v1' or value.get('task')!=task
            or value.get('cap_seconds')!=2700 or value.get('planned_output')!=str(Path(output).resolve())
            or value.get('allowance_seconds')!=seconds or len(value.get('prior',[]))!=2
            or value.get('automatic_retry') is not False):
        raise ValueError('One bound local fit within the retained45minute stage required')
    expected={gap['base_bank_sha256'],bank['base_bank_sha256']};found=set();cost=0.;identities=set()
    for record in value['prior']:
        source=Path(record['result']);review_path=Path(record['review'])
        if (sha(source)!=record['result_sha256'] or sha(review_path)!=record['review_sha256']
                or source.resolve() in identities):raise ValueError('Changed/duplicate prior fitting charge')
        identities.add(source.resolve());fit=read(source);review=read(review_path)
        if (fit.get('task')!=task or fit.get('status')!='complete' or review.get('status')!='verified'
                or review.get('task')!=task or review['proof']['fit_result_sha256']!=sha(source)):
            raise ValueError('Each prior fit requires its existing independent review')
        bound=fit['binding'];bank_sha=bound['bank_sha256'];found.add(bank_sha)
        if bank_sha!=sha(bound['bank']) or review['proof']['bank_sha256']!=bank_sha:
            raise ValueError('Prior charge belongs to another human/native bank')
        wall=fit['wall_seconds']
        if type(wall) not in (int,float) or not math.isfinite(wall) or wall<=0 or record['wall_seconds']!=wall:
            raise ValueError('Actual prior local fitting duration required')
        cost+=wall
    if found!=expected or not 0<seconds<=2700-cost or abs(value['charged_prior_seconds']-cost)>1e-8:
        raise ValueError('Prior fits missing or retained local fitting budget exceeded')
    return dict(path=str(path),sha256=sha(path),charged_prior_seconds=cost,allowance_seconds=seconds,
                cap_seconds=2700,remaining_after_full_allowance_seconds=2700-cost-seconds)
