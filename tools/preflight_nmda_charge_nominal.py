"""Independent source/privacy/schedule/parameter preflight; no API or fitting."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.audit_archived_operating_controls import bind,bound
from tools.kaggle_parallel_vision import write_json
from tools.nmda_charge_graph_source import verify
from tools.nmda_charge_nominal_source import derive


def preflight(jobs,output):
    jobs,output=Path(jobs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent source preflight')
    tick,cpu=time.monotonic(),time.process_time();manifest=json.loads(jobs.read_text());work=output.parent
    prepared=bound(bind(work/'preparation.json'))
    if prepared['jobs']!=bind(jobs) or prepared['status']!='prepared_not_submitted':raise ValueError('Prepared manifest identity differs')
    review=bound(prepared['CPU_independent_review'])
    if review['status']!='verified' or not review['old_default_physics_preserved']:raise ValueError('Full independent CPU review required')
    verify(ROOT)
    if (ROOT/'behavioral/research/nmda_charge_nominal.py').read_bytes()!=derive(ROOT):raise ValueError('Retained native probe changed')
    if len(manifest['jobs'])!=2 or {(j['account'],j['profile'],j['n_choices']) for j in manifest['jobs']}!={('yasharrs','yasharrs',3),('yasharrshahir','personal',4)}:
        raise ValueError('Exactly two separately owned nominal-only jobs required')
    reference=bound(review['CPU_reference']);source=prepared['source_bundle']
    if bind(source['path'])!=source:raise ValueError('Prepared source bytes changed')
    with zipfile.ZipFile(source['path']) as archive:
        if archive.testzip() is not None:raise ValueError('Source CRC failure')
        inventory=json.loads(archive.read('source_manifest.json'))
        if any(inventory[n] for n in ('contains_human_data','human_outcomes_included','contains_vision_weights')):
            raise ValueError('Forbidden private data payload')
        if set(archive.namelist())!=set(inventory['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried payload')
        for name,digest in inventory['files'].items():
            raw=archive.read(name)
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Source hash differs')
            if re.search(rb'KGAT_[0-9a-fA-F]{32}',raw):raise ValueError('Credential-shaped data in source capsule')
            if name.endswith('.py'):
                if (ROOT/name).read_bytes()!=raw:raise ValueError('Archived physical code differs from checked source')
            elif not (name.endswith('.npz') or name=='validation_evidence/nmda_charge/report.json'):
                raise ValueError('Unexpected file type in physical-only capsule')
        if json.loads(archive.read('validation_evidence/nmda_charge/report.json'))!=reference:raise ValueError('CPU fixture metadata changed')
    checks=[]
    for job in manifest['jobs']:
        k=job['n_choices'];directory=Path(job['directory']);metadata=json.loads((directory/'kernel-metadata.json').read_text())
        if (job['tasks']!=[f'{k}class'] or job['native_control_paths']!=80 or job['new_native_image_paths']!=0
                or job['native_seed']!=1729 or job['required_GPU_workers']!=2
                or any(job[n] for n in ('snn_training','human_fitting','human_data_uploaded'))
                or job['nmda_area_points']!=reference['parameter_cases']['charge_ab']):raise ValueError('Frozen scientific scope differs')
        expected=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.)
        if job['decision_readout']!=expected:raise ValueError('Registered nominal readout changed')
        spec=job['bundle_input']
        if (spec['ref'].split('/')[0]!=job['account'] or spec['version']!=1 or spec['is_private'] is not True
                or job['bundle_sha256']!=source['sha256'] or spec['sha256']!=source['sha256']):raise ValueError('Owned private immutable source required')
        if (metadata['id']!=job['kernel_slug'] or metadata['is_private'] is not True or metadata['enable_gpu'] is not True
                or metadata['machine_shape']!='NvidiaTeslaT4' or metadata['dataset_sources']!=[spec['ref']]
                or metadata['kernel_sources'] or metadata['competition_sources']):raise ValueError('Private GPU notebook metadata differs')
        notebook_path=directory/metadata['code_file']
        if bind(notebook_path)['sha256']!=job['notebook_sha256']:raise ValueError('Notebook source changed')
        notebook=json.loads(notebook_path.read_text())
        code=notebook['cells'][1]['source'];tree=ast.parse(code)
        embedded=json.loads(ast.literal_eval(tree.body[0].value))
        if embedded!={n:v for n,v in job.items() if n!='notebook_sha256'}:raise ValueError('Embedded physical job differs')
        for cell in notebook['cells']:
            if cell['cell_type']=='code' and (cell['outputs'] or cell['execution_count'] is not None):raise ValueError('Notebook contains unregistered results')
        with np.load(work/'source_portable'/job['nominal_anchor']['relative_path'],allow_pickle=False) as a:
            if a['pool_counts'].shape!=(20,k,30000) or not np.allclose(a['time_ms'],np.arange(30000)*.1,rtol=0,atol=1e-8):
                raise ValueError('Original full-native anchor geometry differs')
        checks.append(dict(job=job['job'],task=f'{k}class',private_owned_source=True,CPU_qualified=True,
                           old_raw_anchor=job['nominal_anchor'],new_native_image_paths=0,planned_nominal_control_paths=80))
    result=dict(status='verified_not_submitted',jobs_manifest=bind(jobs),preparation=bind(work/'preparation.json'),
        CPU_independent_review=prepared['CPU_independent_review'],source_bundle=source,jobs=checks,
        private_sources_only=True,contains_raw_humans=False,contains_SNN_weights=False,
        actual_GPU_utilization_unverified=True,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        reviewer_source_sha256=bind(__file__)['sha256'])
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=preflight(args.jobs,args.output)
    print(json.dumps(dict(status=result['status'],jobs=len(result['jobs']))))
