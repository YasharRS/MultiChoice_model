"""Retain a TRAIN-nominated alternative without relabeling it as the winner.

If the complexity tie-break retained the reference, independent native sampling
can still compare its already refined visual-TRAIN alternative. The original
deployment lock and all nested validation results remain unchanged.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse
import copy
import json
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.observation import make_target,make_native
from behavioral.research import fast_observation
from tools.fit_coupling_humans import load_bank,best_record


def nominee(selection):
    chosen=next(r for r in selection['refined'] if r['id']==selection['selected_id'])
    remaining=[r for r in selection['refined'] if r.get('status')=='converged' and
               r['view_spec']['physical_candidate']!=chosen['view_spec']['physical_candidate']]
    if not remaining:raise ValueError('No independently refined distinct physical alternative')
    return best_record(remaining)


def extend(lock_path,human_root,output):
    lock_path,human_root,output=map(lambda p:Path(p).resolve(),(lock_path,human_root,output))
    original=read(lock_path);proof=read(lock_path.parent/'lock_verification.json')
    if proof['status']!='verified_without_refitting' or proof['deployment_lock_sha256']!=sha(lock_path):
        raise ValueError('Verified immutable parent deployment lock required')
    if output.exists():raise FileExistsError('Preserve alternative nominations separately')
    bank,human,native,controls,coverage=load_bank(original['bank'],human_root)
    selection=read(original['selection']);alternative=nominee(selection);v=alternative['view']
    if bank['views'][v]!=alternative['view_spec'] or not controls[v]['controls_eligible']:
        raise ValueError('Alternative is not the same technically eligible native model')
    output.mkdir(parents=True);deadline=time.monotonic()+2700
    for p in lock_path.parent.glob('*.json'):
        if p.name in ('selection.json','moment_screen.json') or p.name.startswith('confirmation_'):
            shutil.copy2(p,output/p.name)
    nomination=dict(id=alternative['id'],view=v,view_spec=alternative['view_spec'],confidence=alternative['confidence'],
        aggregate_inner_TRAIN=alternative['aggregate'],primary_selection=selection['selected_id'],primary_selection_unchanged=True,
        parent_lock=str(lock_path),parent_lock_sha256=sha(lock_path),purpose='Independent sampling comparison of an unpromoted nominated alternative',
        selection_uses_fresh_R10_outcomes=False,uses_outer_heldout_scores_to_choose_alternative=False,goal_complete=False)
    write(output/'alternative_nomination.json',nomination)
    target=make_target(human,int(bank['task'][0]))
    cal=fast_observation.fit(target,make_native(native[v],int(bank['task'][0])),alternative['confidence'],refine=True,deadline=deadline,
        progress=lambda d:write(output/'progress.json',dict(status='running',phase='calibrate_nominated_alternative',**d)))
    if cal['status']!='converged':raise ValueError('Alternative calibration did not converge')
    result=copy.deepcopy(original);result['calibrations']['alternative']=dict(view=bank['views'][v],confidence=alternative['confidence'],calibration=cal)
    result.update(selection=str(output/'selection.json'),selection_sha256=sha(output/'selection.json'),
        nominated_alternative=nomination,alternative_is_primary_selected=False,
        primary_selected_unchanged=True,parent_deployment_lock=str(lock_path),parent_deployment_lock_sha256=sha(lock_path),
        extension_code_sha256=sha(__file__))
    write(output/'deployment_lock.json',result);write(output/'progress.json',dict(status='complete',phase='nominated_not_promoted'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=2700):r=extend(a.lock,a.human_root,a.output)
    print(json.dumps(dict(status='nominated_not_promoted',task=r['task'],alternative=r['nominated_alternative']['id'],goal_complete=False)))
