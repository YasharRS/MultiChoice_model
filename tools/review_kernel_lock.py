"""Separate kernel follow-up; immutable parent review_deployment_lock.py SHA256 16c6fa56026fe66a6962041053232877bb82530000e853e0044051abef35faa4.
Nomination for neural replication is not human-fit acceptance.
"""
"""Independently reconstruct a deployment lock, without new optimization."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.observation import make_target,make_native
from tools.fit_kernel_humans import load_bank
from tools.review_kernel_humans import check_selection,check_calibration


def review(lock_path,human_root):
    lock_path,human_root=map(Path,(lock_path,human_root));root=lock_path.parent;lock=read(lock_path)
    output=root/'lock_verification.json'
    if output.exists():raise FileExistsError('Preserve each deployment verification')
    if sha(lock['selection'])!=lock['selection_sha256']:raise ValueError('Locked selection changed')
    bank,human,native,controls,coverage=load_bank(lock['bank'],human_root)
    from tools.background_constraints import eligible_views
    eligible=eligible_views(bank,controls,lock.get('background_constraint'))
    allowed={v:native[v] for v in eligible};k=int(lock['task'][0])
    checks=check_selection(root,read(root/'selection.json'),human,allowed,bank['views'],'source',k)
    if lock.get('nominated_alternative'):
        from tools.lock_nominated_alternative import nominee
        chosen=nominee(read(root/'selection.json'));nomination=lock['nominated_alternative']
        if chosen['id']!=nomination['id'] or chosen['view_spec']!=lock['calibrations']['alternative']['view']:
            raise ValueError('Alternative differs from its TRAIN-only nomination')
        parent=read(lock['parent_deployment_lock'])
        if sha(lock['parent_deployment_lock'])!=lock['parent_deployment_lock_sha256'] or any(lock['calibrations'][name]!=parent['calibrations'][name] for name in ('reference','selected')):
            raise ValueError('The original primary selection/calibration changed')
    target=make_target(human,k)
    for part in lock['calibrations'].values():
        v=next(i for i,spec in enumerate(bank['views']) if spec==part['view'])
        check_calibration(target,make_native(native[v],k),part['calibration'],part['confidence'])
    result=dict(status='verified_without_refitting',deployment_lock_sha256=sha(lock_path),training_inner_scores_reconstructed=checks,
        all20_calibrations_reconstructed=len(lock['calibrations']),new_optimized_fits=0,new_neural_paths=0,code_sha256=sha(__file__),goal_complete=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','human-root'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(review(a.lock,a.human_root)))
