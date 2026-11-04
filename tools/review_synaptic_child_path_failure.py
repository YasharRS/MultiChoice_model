"""Seal all failed artifacts and the demonstrated pre-simulation import cause."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha256_file(p))


def review(jobs,terminal,output):
    jobs,terminal,output=map(lambda p:Path(p).resolve(),(jobs,terminal,output))
    if output.exists():raise FileExistsError('Preserve every failure closure')
    manifest=json.loads(jobs.read_text());state=json.loads(terminal.read_text());checks=[]
    if manifest['run_id']!=state['run_id'] or len(manifest['jobs'])!=2:raise ValueError('Exact two-job run required')
    controller=json.loads((terminal.parent/'synaptic_controller.json').read_text())
    if controller['status']!='technical_failure_preserved' or controller.get('child_pid'):
        raise ValueError('Existing controller/download must be terminal before a corrective preparation')
    total_files=total_bytes=0
    for job in manifest['jobs']:
        saved=state['jobs'][job['job']]
        if saved['status']!='ERROR' or saved['version_number']!=1 or saved['ref']!=job['kernel_slug']:
            raise ValueError('Exact failed terminal version required')
        inv=WindowsArtifactInventory(terminal.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,terminal.parent)
        if not inv.value['backup_complete'] or inv.unavailable:raise ValueError('Every published payload must be preserved')
        report=inv.json('human_outputs/report.json');k=job['n_choices']
        if report.get('cases') or report['error']!='RuntimeError: Native timing child failed':
            raise ValueError('Not the demonstrated pre-simulation child failure')
        logs=[]
        for gpu in (0,1):
            p=f'human_outputs/K{k}/gpu{gpu}.log';text=inv.get(p).read_text()
            if "ModuleNotFoundError: No module named 'behavioral'" not in text:
                raise ValueError('A different cause requires independent diagnosis')
            logs.append(bind(inv.get(p)))
        notebook=json.loads((Path(job['directory'])/'synaptic_precision.ipynb').read_text())
        body=notebook['cells'][1]['source']
        if isinstance(body,list):body=''.join(body)
        if "os.environ['PYTHONPATH']" in body or 'sys.path.insert(0,str(code))' not in body:
            raise ValueError('Failed bootstrap differs from the observed missing child path')
        total_files+=len(inv.files);total_bytes+=sum(v['downloaded_bytes'] for v in inv.value['files'])
        checks.append(dict(ref=saved['ref'],version=1,inventory=bind(inv.path),report=bind(inv.get('human_outputs/report.json')),
            child_logs=logs,published_files=len(inv.files),actual_neural_paths=0,
            actual_CUDA_kernel_parity_not_reached=True,hardware_inventory=report['gpu_preflight']['gpu']))
    result=dict(schema='preserved_synaptic_bootstrap_failure_v30',status='verified_technical_failure_preserved',
        jobs_manifest=bind(jobs),terminal_state=bind(terminal),jobs=checks,published_files=total_files,
        published_bytes=total_bytes,cause='Checked code was added only to parent sys.path; child Python could not import behavioral package.',
        proposed_change='Propagate the identical immutable source directory through PYTHONPATH; cold child import test from a foreign cwd.',
        model_source_changes_required=0,new_source_uploads_required=0,new_human_fits=0,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','terminal','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.jobs,a.terminal,a.output)
    print(json.dumps(dict(status=r['status'],files=r['published_files'],bytes=r['published_bytes'])))
