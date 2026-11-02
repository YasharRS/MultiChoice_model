"""Independent actual-input replay plus directional-gradient preflight, no fit."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.drive_time_bridge import loss_gradient
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def check(inputs,output):
    tick=time.monotonic();cpu=time.process_time();inputs,output=Path(inputs),Path(output)
    if output.exists():raise FileExistsError('Preserve independent input/gradient proofs')
    prep=read(inputs);require(prep['registration']);reg=read(prep['registration']['path']);require(reg['original_feature_review']);oldproof=read(reg['original_feature_review']['path'])
    if oldproof['status']!='verified':raise ValueError('Exact frozen-feature and target provenance required')
    require(reg['original_inputs'])
    if oldproof['prepared']!=reg['original_inputs']:raise ValueError('Previous independent feature/target proof belongs to different inputs')
    require(reg['native_inputs'])
    native_inputs=read(reg['native_inputs']['path']);checks=[]
    for task,p in prep['tasks'].items():
        require(p);plan=read(p['path']);f=plan['features'];k=len(f['classes']);x=np.load(f['phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path']);d=np.array(f['lengths_s'])
        for key in ('phi','clean_phi','prior'):require(f[key])
        np.testing.assert_allclose(d,np.diff(np.rint(np.arange(31)*10000/30))*.0001,rtol=0,atol=1e-14)
        require(native_inputs['tasks'][task]['arrays']);require(native_inputs['tasks'][task]['metadata'])
        with np.load(native_inputs['tasks'][task]['arrays']['path']) as z:a={n:z[n] for n in z.files}
        meta=read(native_inputs['tasks'][task]['metadata']['path']);raw=np.einsum('ntf,fk->ntk',x,prior,optimize=True);rates=np.maximum(raw,0)*40*f['native_gain']/f['baseline_scale95']
        full=np.einsum('ntk,t->nk',rates,d);early=np.einsum('ntk,t->nk',rates[:,:5],d[:5]);q=lambda v:(v+1e-9)/(v.sum(1,keepdims=True)+k*1e-9)-1/k
        seen=set()
        for i,m in enumerate(meta):
            if m['head_context']!='reference':continue
            j=m['image_index'];seen.add(j)
            np.testing.assert_allclose(a['early'][i],q(early)[j],rtol=0,atol=1e-12);np.testing.assert_allclose(a['full'][i],q(full)[j],rtol=0,atol=1e-12)
            np.testing.assert_allclose(a['amplitude'][i],np.log1p(full[j].sum()/(40*k)),rtol=0,atol=1e-12)
        if len(seen)!=len(x):raise ValueError('All actual presented-image programs must replay')
        directional=0
        for c in plan['contexts']:
            require(c['targets']);require(c['warm_model'])
            with np.load(c['targets']['path']) as z:counts=z['full']
            with np.load(c['warm_model']['path']) as z:warm=z['weights']
            if not np.isclose(counts.sum(),1) or c['scale_hz']!=40*f['native_gain']/f['baseline_scale95']:raise ValueError('Unchanged TRAIN counts/physical scale required')
            # Sparse sample selection depends only on original nonzero TRAIN mass.
            ids=np.flatnonzero(counts.sum(1)>0)[::max(1,len(x)//3)][:3];xx=np.asarray(x[ids]);cc=counts[ids].copy();cc/=cc.sum()
            for family in ('full','drive_time'):
                require(c['links'][family]);beta=read(c['links'][family]['path'])['coefficients']
                value,g=loss_gradient(warm,xx,cc,prior,c['alpha'],d,c['scale_hz'],beta)
                rng=np.random.default_rng(0)
                for j in range(3):
                    v=rng.normal(size=warm.shape);v/=np.linalg.norm(v);eps=1e-6
                    positive=np.einsum('ntf,fk->ntk',xx,warm)>0;plus=np.einsum('ntf,fk->ntk',xx,warm+eps*v)>0;minus=np.einsum('ntf,fk->ntk',xx,warm-eps*v)>0
                    if not np.array_equal(positive,plus) or not np.array_equal(positive,minus):raise ValueError('Directional interval crosses a ReLU kink; preflight cannot assert differentiability')
                    numeric=(loss_gradient(warm+eps*v,xx,cc,prior,c['alpha'],d,c['scale_hz'],beta)[0]-loss_gradient(warm-eps*v,xx,cc,prior,c['alpha'],d,c['scale_hz'],beta)[0])/(2*eps)
                    np.testing.assert_allclose(numeric,np.sum(g*v),rtol=1e-4,atol=1e-6);directional+=1
        checks.append(dict(task=task,all_presented_input_programs_replayed=len(seen),contexts=len(plan['contexts']),directional_derivatives_checked=directional,physical_anchor=f['baseline_scale95']))
    result=dict(schema='drive_time_bridge_actual_input_preflight_v1',status='verified',inputs=binding(inputs),checks=checks,
        original_feature_review=reg['original_feature_review'],no_held_target_file_read=True,new_fits=0,new_native_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_ledger=binding(inputs),all_prior_costs_retained=True,source_sha256=sha(__file__),goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=check(a.inputs,a.output);print(json.dumps(dict(status=r['status'],checks=r['checks'])))
