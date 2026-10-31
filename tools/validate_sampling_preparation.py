"""Execute the exact prepared source-assembly header locally, before submission."""
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import os
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha


def validate(jobs_path,output):
    jobs_path,output=Path(jobs_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each pre-submission source replay')
    job=read(jobs_path)['jobs'][0];lock=read(job['deployment_lock'])
    if sha(job['deployment_lock'])!=job['deployment_lock_sha256']:raise ValueError('Deployment lock changed')
    parent=next(j for j in read(lock['source_jobs'])['jobs'] if j['tasks']==job['tasks'])
    if sha(parent['bundle_path'])!=job['bundle_assembly']['base_sha256']:raise ValueError('Actual private parent source changed')
    output.mkdir(parents=True);os.link(parent['bundle_path'],output/'wang_source.bin')
    notebook_path=Path(job['directory'])/'wang_sampling.ipynb'
    if sha(notebook_path)!=job['notebook_sha256']:raise ValueError('Prepared notebook changed')
    source=read(notebook_path)['cells'][1]['source'];source=''.join(source) if isinstance(source,list) else source;nodes=[]
    for node in ast.parse(source).body:
        nodes.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BUNDLE_BASE64' for t in node.targets):break
    else:raise ValueError('Prepared header has no declared source assembly boundary')
    class LocalInput(ast.NodeTransformer):
        def visit_Constant(self,node):
            return ast.copy_location(ast.Constant(str(output)),node) if node.value=='/kaggle/input' else node
    header=ast.fix_missing_locations(LocalInput().visit(ast.Module(body=nodes,type_ignores=[])))
    namespace={};exec(compile(header,'exact_prepared_source_header','exec'),namespace)
    raw=base64.b64decode(namespace['BUNDLE_BASE64'])
    if hashlib.sha256(raw).hexdigest()!=job['bundle_sha256'] or raw!=Path(job['bundle_path']).read_bytes():
        raise ValueError('Notebook source assembly is not byte-identical to the reviewed local bundle')
    with zipfile.ZipFile(parent['bundle_path']) as before,zipfile.ZipFile(job['bundle_path']) as after:
        fixed=[n for n in before.namelist() if n.startswith(('decision/','evidence_inputs/'))]
        if not all(before.read(n)==after.read(n) for n in fixed):raise ValueError('Wang neurons or sensory evidence changed')
    report=dict(status='passed',jobs_manifest_sha256=sha(jobs_path),source_sha256=job['bundle_sha256'],
        exact_prepared_header_executed=True,source_assembly_byte_identical=True,unchanged_neuron_and_evidence_payloads=len(fixed),
        actual_policy=job['decision_readout'],model_component=job['component'],gpu_used=False,new_neural_trials=0,
        code_sha256=sha(__file__),goal_complete=False)
    write(output/'verification.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(validate(a.jobs,a.output)))
