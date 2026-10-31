"""Independently reconstruct a deployment lock, without new optimization."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.observation import make_target,make_native
from tools.fit_coupling_humans import load_bank
from tools.review_coupling_humans import check_selection,check_calibration


def review(lock_path,human_root):
    lock_path,human_root=map(Path,(lock_path,human_root));root=lock_path.parent;lock=read(lock_path)
    output=root/'lock_verification.json'
    if output.exists():raise FileExistsError('Preserve each deployment verification')
    if sha(lock['selection'])!=lock['selection_sha256']:raise ValueError('Locked selection changed')
    bank,human,native,controls,coverage=load_bank(lock['bank'],human_root)
    allowed={c['index']:native[c['index']] for c in controls if c['controls_eligible']};k=int(lock['task'][0])
    checks=check_selection(root,read(root/'selection.json'),human,allowed,bank['views'],'source',k)
    target=make_target(human,k)
    for part in lock['calibrations'].values():
        v=next(i for i,spec in enumerate(bank['views']) if spec==part['view'])
        check_calibration(target,make_native(native[v],k),part['calibration'],part['confidence'])
    result=dict(status='verified_without_refitting',deployment_lock_sha256=sha(lock_path),training_inner_scores_reconstructed=checks,
        all20_calibrations_reconstructed=2,new_optimized_fits=0,new_neural_paths=0,code_sha256=sha(__file__),goal_complete=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','human-root'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(review(a.lock,a.human_root)))
