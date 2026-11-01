"""Prepare local TRAIN-only nested contexts before the native point results exist."""
from __future__ import annotations
import argparse,os,sys
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.staged_pooled_protocol import task_contexts
from tools.collect_staged_intrinsic import registered_scope
from tools.fit_pooled_observation import checked_protocol


def prepare(jobs_path,protocol_path,output):
    jobs_path,protocol_path,output=map(lambda p:Path(p).resolve(),(jobs_path,protocol_path,output))
    if output.exists():raise FileExistsError('Keep every protocol preparation immutable')
    manifest=read(jobs_path);parent=checked_protocol(protocol_path);human=read_rows(parent['dataset']['trials_path'])
    if len(manifest['jobs'])!=2 or len(human)!=25200:raise ValueError('Both tasks and the original25200-row table required')
    output.mkdir(parents=True)
    result=dict(schema='staged_pooled_human_protocol_v1',status='registered_before_native_result_review',
        parent_protocol=dict(path=str(protocol_path),sha256=sha(protocol_path)),
        jobs_manifest=dict(path=str(jobs_path),sha256=sha(jobs_path)),dataset=parent['dataset'],tasks={},
        selection_rule='Within each outer TRAIN, compare all technically eligible points using four original inner folds; never choose on outer held-out outcomes. Preserve both confidence arms and protect choices.',
        primary_endpoints_unchanged=True,raw_human_upload=False,full_human_fit_acceptance_met=False,goal_complete=False)
    for job in manifest['jobs']:
        registered_scope(job)
        if job['protocol_sha256']!=sha(protocol_path):raise ValueError('Original protocol differs')
        task=job['tasks'][0]
        result['tasks'][task]=task_contexts(human,task,parent['tasks'][task],job['native_plan']['sources'])
        print(task,result['tasks'][task]['human_rows'],'rows; original5folds/4nestedfolds;200 TRAIN-only bootstraps',flush=True)
    write(output/'protocol.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','protocol','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();prepare(a.jobs,a.protocol,a.output)
