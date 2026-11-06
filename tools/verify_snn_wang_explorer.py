"""Independently replay the portable evidence and execute every notebook code cell."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'


def verify(folder):
    import numpy as np
    folder=Path(folder).resolve();data=folder/'explorer_data'
    # The local numerical venv shares the user's pure-Python display installation.
    try:import IPython
    except ImportError:
        candidate=Path(os.environ.get('APPDATA',''))/'Python/Python313/site-packages'
        if candidate.is_dir():sys.path.append(str(candidate))
        import IPython
    meta=json.loads((data/'manifest.json').read_text());proof={}
    for task,spec in meta['tasks'].items():
        with np.load(data/(task+'.npz'),allow_pickle=False) as a:
            omega=np.random.default_rng(spec['rff_seed']).standard_normal((3600,128))
            worst=0.
            for e in spec['examples']:
                key=f"example_{e['index']}"
                x=a[key+'_regional_events'].reshape(30,3600).astype(np.float64)
                angle=np.cumsum(x,axis=0) @ (omega*a['inverse_rms'][:,None])*np.sqrt(2*spec['gamma'])
                phi=np.concatenate([np.cos(angle)-1,np.sin(angle)],axis=1)/np.sqrt(128)
                evidence=np.maximum(phi@a['connector_weights'],0)
                error=float(np.max(abs(evidence-a[key+'_raw_evidence'])))
                assert np.allclose(evidence,a[key+'_raw_evidence'],rtol=1e-10,atol=1e-10)
                worst=max(worst,error)
                assert hashlib.sha256((data/e['image']).read_bytes()).hexdigest()==e['image_sha256']
            proof[task]=dict(independent_dense_replay_max_abs_error=worst,examples=len(spec['examples']))
    os.environ['SNN_WANG_EXPLORER_DATA']=str(data)
    os.environ['SNN_WANG_EXPLORER_OUTPUT']=str(folder/'local_figures')
    os.environ['MPLBACKEND']='Agg'
    notebook=folder/'SNN_Wang_Visual_Explorer.ipynb'
    nb=json.loads(notebook.read_text(encoding='utf-8'));namespace={};start=time.monotonic()
    with (folder/'local_execution.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        for i,cell in enumerate(nb['cells']):
            if cell['cell_type']=='code':
                print('EXECUTING CELL',i,flush=True)
                try:exec(compile(cell['source'],f'notebook_cell_{i}','exec'),namespace)
                except Exception:traceback.print_exc();raise
    report=dict(status='all_cells_passed',notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                data_zip_sha256=hashlib.sha256((folder/'snn_wang_explorer_data.zip').read_bytes()).hexdigest(),
                seconds=time.monotonic()-start,figures=namespace['SAVED'],independent_replay=proof,
                plotly_locally_executed='plotly.graph_objects' in sys.modules)
    (folder/'local_execution.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    verify(p.parse_args().folder)
