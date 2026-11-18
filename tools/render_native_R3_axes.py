"""Redraw saved, verified R3 figures with shared data-and-SEM y-axis limits.

No fitting, scoring, simulation or values change. Original full-scale figures
remain intact. The complete source transform is recorded in the new manifest.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import plot_filtered_intrinsic_r3 as original

def pin(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)

def read_saved(path):
    path=Path(path).resolve()
    manifest=json.loads((path.parent/'manifest.json').read_text())
    expected=next(row for row in manifest['files'] if Path(row['path']).resolve()==path)
    assert pin(path)==expected, 'Saved numeric plot data changed'
    return json.loads(path.read_text())

def limits_for(datasets):
    result={}
    for endpoint,factor,step in (('accuracy',100.,5.),('DT',1.,.05)):
        bounds=[]
        for data in datasets:
            for cells in [data['human'],*[arm['cells'] for arm in data['native']]]:
                for cell in cells:
                    mean,error=cell[endpoint]['mean'],cell[endpoint]['SEM']
                    assert math.isfinite(mean) and math.isfinite(error) and error>=0
                    bounds.extend((factor*(mean-error),factor*(mean+error)))
        lower,upper=min(bounds),max(bounds)
        padding=max(.05*(upper-lower),1. if endpoint=='accuracy' else .01)
        lo=step*math.floor((lower-padding)/step)
        hi=step*math.ceil((upper+padding)/step)
        if endpoint=='accuracy':
            lo=min(lo,25.)  # Keep both task chance levels inside the zoomed view.
            if lower>=0 and upper<=100:
                lo=max(0.,lo)
                hi=min(100.,hi)
        else:
            lo=max(0.,lo)
        assert lo<=lower and hi>=upper, 'A y-axis would clip an error bar'
        result[endpoint]=[round(lo,8),round(hi,8)]
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k3-data',type=Path,required=True)
    parser.add_argument('--k4-data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists(), 'Use a fresh display directory'
    paths=[args.k3_data,args.k4_data]
    data=[read_saved(path) for path in paths]
    assert [item['task'] for item in data]==['3class','4class']
    limits=limits_for(data)
    edits=[('ax.set_ylim(0, 104)',"ax.set_ylim(*limits['accuracy'])"),
           ('row_axes[1].set_ylim(0, time_top)',"row_axes[1].set_ylim(*limits['DT'])"),
           ('{k}-choice task | measured native R3 circuit comparison','{k}-choice task | native R3 | zoomed Y axes')]
    source=inspect.getsource(original.render)
    for before,after in edits:
        assert source.count(before)==1
        source=source.replace(before,after)
    namespace=dict(math=math,fmean=fmean,stdev=stdev,limits=limits)
    exec(compile(source,str(__file__)+'::display_only','exec'),namespace)
    args.output.mkdir(parents=True)
    for item in data:
        namespace['render'](item,args.output)
    (args.output/'renderer_function.py').write_text(source,encoding='utf8')
    manifest=dict(schema='native_R3_shared_y_axes_display_v1',source=pin(__file__),
        original_renderer=pin(original.__file__),unchanged_numeric_data=[pin(path) for path in paths],
        axis_limits=limits,policy='Same endpoint limits across both tasks, all classes and pooled panels; includes all mean±SEM bars and both chance levels. Zoom is explicitly titled.',
        exact_display_edits=edits,new_fit=False,new_score=False,new_simulation=False,
        files=[pin(path) for path in args.output.iterdir()])
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(output=str(args.output),axis_limits=limits,new_fit=False)))

if __name__=='__main__':main()
