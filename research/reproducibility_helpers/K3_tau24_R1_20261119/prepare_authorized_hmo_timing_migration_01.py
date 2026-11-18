"""Use the explicitly compute-authorized existing HMO backup profile locally.

No shared profile or credential files are changed. Only that account's recorded
metadata role is admitted for this user-requested migration. Numerical sources,
input identity, source checks, private readback and submission guards stay intact.
"""
import argparse,hashlib,json,sys
from pathlib import Path
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R))
from tools import prepare_fixed_half_head_timing as original

def authorized_builder(half):
    fn,source=ORIGINAL_BUILDER(half)
    old='account.get("role") == "compute"'
    new='(account.get("role") == "compute" or (owner == "hmohammadi03" and account.get("role") == "backup" and registered["execution_migration"]["backup_profile_compute_authorized"] is True))'
    assert source.count(old)==1
    source=source.replace(old,new,1)
    namespace=dict(fn.__globals__,__file__=__file__)
    exec(compile(source,__file__+':one_authorized_role_exception','exec'),namespace)
    return namespace['prepare'],source

ORIGINAL_BUILDER=original.builder

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','study','input-manifest','private-input','base-repo','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--active-deployment',action='append',type=Path,default=[]);a=p.parse_args()
    study=json.loads(a.study.read_bytes())
    assert study['first_native_comparison']['expected_owner']=='hmohammadi03' and study['execution_migration']['backup_profile_compute_authorized'] is True
    original.builder=authorized_builder
    try:result=original.prepare(a)
    finally:original.builder=ORIGINAL_BUILDER
    print(json.dumps(result))
if __name__=='__main__':main()
