"""Charge matched496, gap880 and intrinsic1336 before any paired human fit.

The new family/timestamp does not create a new45-minute allowance. All three
actual earlier fitting durations and independently reviewed identities remain
charged. An incomplete new attempt is retained, never automatically retried.
"""
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha

SCHEMA='retained_paired_learning_fit_budget_v1'


def checked_budget(path,task,bank_path,output,seconds):
    if path is None:raise ValueError('Explicit cumulative paired-learning human fitting budget required')
    path=Path(path).resolve();value=read(path);bank=read(bank_path)
    control=read(bank['base_bank']);gap=read(control['base_bank']);matched=read(gap['base_bank'])
    if (task!='3class' or value.get('schema')!=SCHEMA or value.get('task')!=task
            or value.get('cap_seconds')!=2700 or value.get('planned_output')!=str(Path(output).resolve())
            or value.get('bank_sha256')!=sha(bank_path) or value.get('allowance_seconds')!=seconds
            or len(value.get('prior',[]))!=3 or value.get('automatic_retry') is not False):
        raise ValueError('One bound K3 fit within the retained45minute stage required')
    lineage=[(bank,'paired_learning_extended_human_bank_v1',1678),
             (control,'control_qualified_intrinsic_image_human_bank_v1',1336),
             (gap,'gap_integral_extended_human_bank_v1',880),
             (matched,'matched_frozen_SNN_Wang_human_bank_v1',496)]
    if any(m.get('task')!=task or m.get('schema')!=schema or len(m.get('views',[]))!=n
           for m,schema,n in lineage):
        raise ValueError('All four original fitting-bank identities/counts required')
    if (sha(bank['base_bank'])!=bank['base_bank_sha256']
            or sha(control['base_bank'])!=control['base_bank_sha256']
            or sha(gap['base_bank'])!=gap['base_bank_sha256']):
        raise ValueError('Changed historical fitting-bank lineage')
    expected={bank['base_bank_sha256'],control['base_bank_sha256'],gap['base_bank_sha256']}
    found=set();identities=set();cost=0.
    for record in value['prior']:
        source=Path(record['result']);review_path=Path(record['review'])
        if (sha(source)!=record['result_sha256'] or sha(review_path)!=record['review_sha256']
                or source.resolve() in identities):
            raise ValueError('Changed/duplicate prior human fitting charge')
        identities.add(source.resolve());fit=read(source);review=read(review_path)
        if (fit.get('task')!=task or fit.get('status')!='complete' or review.get('status')!='verified'
                or review.get('task')!=task or review['proof']['fit_result_sha256']!=sha(source)):
            raise ValueError('Every historical fitting charge requires its independent review')
        bank_sha=fit['binding']['bank_sha256'];found.add(bank_sha)
        if bank_sha!=sha(fit['binding']['bank']) or review['proof']['bank_sha256']!=bank_sha:
            raise ValueError('A prior fit belongs to another bank')
        wall=fit['wall_seconds']
        if (type(wall) not in (int,float) or not math.isfinite(wall) or wall<=0
                or record['wall_seconds']!=wall):
            raise ValueError('Actual earlier fitting durations required')
        cost+=wall
    if (found!=expected or len(found)!=3 or type(seconds) not in (int,float)
            or not math.isfinite(seconds) or not 0<seconds<=2700-cost
            or abs(value['charged_prior_seconds']-cost)>1e-8):
        raise ValueError('Missing prior fit or cumulative human fitting budget exceeded')
    return dict(path=str(path),sha256=sha(path),charged_prior_seconds=cost,allowance_seconds=seconds,
                cap_seconds=2700,remaining_after_full_allowance_seconds=2700-cost-seconds)


def prepare(bank_path,results,reviews,output,seconds,budget_path):
    bank_path,output,budget_path=map(lambda p:Path(p).resolve(),(bank_path,output,budget_path))
    if budget_path.exists() or output.exists():raise FileExistsError('Preserve each paired fitting allowance/attempt')
    if len(results)!=3 or len(reviews)!=3:raise ValueError('All three earlier result/review pairs required')
    prior=[]
    for result,review in zip(results,reviews):
        result,review=Path(result).resolve(),Path(review).resolve()
        prior.append(dict(result=str(result),result_sha256=sha(result),review=str(review),
            review_sha256=sha(review),wall_seconds=read(result)['wall_seconds']))
    value=dict(schema=SCHEMA,task='3class',cap_seconds=2700,planned_output=str(output),
        bank_sha256=sha(bank_path),allowance_seconds=seconds,prior=prior,
        charged_prior_seconds=sum(r['wall_seconds'] for r in prior),automatic_retry=False)
    write(budget_path,value)
    return checked_budget(budget_path,'3class',bank_path,output,seconds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','output','budget-path'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prior-results',type=Path,nargs=3,required=True)
    p.add_argument('--prior-reviews',type=Path,nargs=3,required=True)
    p.add_argument('--seconds',type=float,required=True);a=p.parse_args()
    print(json.dumps(prepare(a.bank_path,a.prior_results,a.prior_reviews,a.output,a.seconds,a.budget_path)))
