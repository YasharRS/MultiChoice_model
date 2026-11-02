"""Freeze connector training inputs without copying features or held targets."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time,shutil
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def prepare(registration,output):
    tick=time.monotonic();cpu=time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve input preparation attempts')
    reg=read(registration)
    for key in ('original_inputs','native_review','authorization','prior_ledger'):require(reg[key])
    for path,h in reg['source_sha256'].items():
        if sha(ROOT/path)!=h:raise ValueError('Registered input preparation changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['output_forecast_bytes']+reg['save_reserve_bytes']:raise OSError('Input/save reserve forecast does not fit')
    inputs=read(reg['original_inputs']['path']);require(inputs['protocol']);protocol=read(inputs['protocol']['path']);native=read(reg['native_review']['path'])
    if native['status']!='verified' or not all(x['eligible_for_proposals'] for x in native['summary'].values()):raise ValueError('Qualified native response control required')
    output.mkdir();tasks={}
    for task in ('3class','4class'):
        spec=inputs['tasks'][task];require(spec['worker_plan']);original=read(spec['worker_plan']['path']);f=original['features'];k=len(f['classes'])
        for key in ('phi','clean_phi','prior','fixed_visual_mapping','spike_cache_proof'):require(f[key])
        prior=np.load(f['prior']['path']);clean=np.load(f['clean_phi']['path'],mmap_mode='r');e=np.maximum(clean.reshape(-1,256)@prior,0)
        scale=float(np.quantile(e[e>0],.95));np.testing.assert_allclose(scale,f['baseline_scale95'],rtol=0,atol=1e-10)
        scale=float(f['baseline_scale95'])  # Transport the exact original anchor, not a rounded recomputation.
        old=[]
        for spec_old in reg['old_fit_banks'][task]:require(spec_old);old.extend(read(spec_old['path'])['contexts'])
        contexts=[]
        for c in original['contexts']:
            require(c['targets']);oldc=next(x for x in old if x['name']==c['name']);require(oldc['model'])
            if oldc['status']!='converged' or oldc['train_signature']!=c['train_signature']:raise ValueError('Valid ownTRAIN warm model required')
            fold=protocol['tasks'][task]['folds'][c['grouping']][c['fold']]
            if c['train_signature']!=fold['train_signature']:raise ValueError('Original TRAIN split changed')
            with np.load(c['targets']['path']) as z:counts=z['full']
            if c['grouping']=='source' and any(counts[i].sum()>0 and s['source_id'] not in fold['train_ids'] for i,s in enumerate(f['samples'])):raise ValueError('Held source entered TRAIN')
            nr=next(x for x in native['contexts'] if x['task']==task and x['context']==c['name']);require(nr['result']);nr=read(nr['result']['path'])
            links={}
            for family in ('full','drive_time'):
                spec_link=nr['full_models'][family];require(spec_link);model=read(spec_link['path'])
                if model['status']!='converged':raise ValueError('Invalid neural link')
                links[family]=spec_link
            if not nr['gate']['qualified']:raise ValueError('Unqualified drive/time context cannot be promoted')
            contexts.append(dict(name=c['name'],grouping=c['grouping'],fold=c['fold'],train_signature=c['train_signature'],train_rows=c['train_rows'],
                targets=c['targets'],warm_model=oldc['model'],alpha=oldc['alpha'],links=links,
                scale_anchor='immutable_original_visual_cleanTRAIN_positive_q95',positive_scale95=scale,scale_hz=40*f['native_gain']/scale))
        plan=dict(task=task,features=f,contexts=contexts,protocol=inputs['protocol'],registration=binding(registration),
            explicit_scale_semantics='Fixed original VISUAL-head cleanTRAIN q95, not recalculated from new head. Same physical scale in training and export.',held_target_paths_included=False)
        p=output/(task+'_plan.json');write_json(p,plan);tasks[task]=binding(p)
    result=dict(schema='drive_time_bridge_fixed_inputs_v1',status='prepared',registration=binding(registration),tasks=tasks,
        all_original_human_rows=25200,raw_human_uploaded=False,held_target_paths_included=False,new_fits=0,new_native_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=prepare(a.registration,a.output);print(json.dumps({'status':r['status']}))
