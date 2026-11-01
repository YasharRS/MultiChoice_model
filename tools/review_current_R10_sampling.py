"""Fixed-image native precision, separate from human/observer uncertainty.

No neural simulation, fitting, candidate selection or acceptance changes.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha,write
from behavioral.research.native_stream_precision import precision
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target
from tools.fit_pooled_observation import checked_protocol,read_native


def figure(task,report,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    data=report['noise_summary'];x=data['noise_levels']
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),constrained_layout=True)
    for ax,name,label in zip(axes.flat,('accuracy','unique_fraction','L_s','gap_hz'),
        ('Correct choice probability','Unique neural decision probability','Neural latency L (s; not human DT/RT)','Winner–runner-up rate gap (Hz)')):
        y=np.asarray(data['point'][name],dtype=float);bounds=data['intervals'][name]
        ax.plot(x,y,'o-',color='#286e9f',label='Fixed model / actualR10')
        ax.fill_between(x,np.asarray(bounds['lower'],float),np.asarray(bounds['upper'],float),color='#286e9f',alpha=.18,label='Shared-stream95% interval')
        if name=='accuracy':ax.plot(x,data['fixed_human_accuracy'],'ko--',label='Human pooled mean (fixed here)')
        ax.set(xlabel='Gray-pixel noise fraction',ylabel=label,xticks=x);ax.grid(alpha=.2)
        if name in ('accuracy','unique_fraction'):ax.set_ylim(0,1)
        else:ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.suptitle(task+': fixed full noisy stimuli, conditional native sampling only\nResample shared(seed,slot) clusters; human and calibration uncertainty excluded',fontsize=11)
    path=output/(task+'_native_stream_precision.png');fig.savefig(path,dpi=175);plt.close(fig);return str(path)


def review(protocol_path,bank_path,output):
    protocol_path,bank_path,output=map(lambda p:Path(p).resolve(),(protocol_path,bank_path,output))
    if output.exists():raise FileExistsError('Preserve each descriptive native review')
    protocol=checked_protocol(protocol_path);bank=read(bank_path)
    registration=read(ROOT/'research/CURRENT_REFERENCE_R10_REGISTRATION_20261101.json')
    if (bank.get('schema')!='current_trained_full_noisy_R10_bank_v1' or bank.get('status')!='verified'
            or bank['collector_sha256']!=sha(ROOT/'tools/collect_current_noisy_r10.py')
            or bank['parallel_verifier_sha256']!=sha(ROOT/'behavioral/research/current_repeat_validation.py')
            or bank['jobs_manifest_sha256']!=registration['jobs']['sha256']
            or bank['cohort_sha256']!=protocol['dataset']['cohort_sha256']):raise ValueError('Verified registered current native bank required')
    human=read_rows(protocol['dataset']['trials_path']);tasks={};output.mkdir(parents=True)
    for task in ('3class','4class'):
        k=int(task[0]);entry=next(e for e in bank['jobs'] if e['task']==task)
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Native paths changed')
        rows=read_native(entry['endpoint_path']);h=[r for r in human if r['task']==task]
        # Reuse registered scales for the target container; this descriptive
        # native report uses its choice matrix only, never an acceptance scale.
        norms=protocol['tasks'][task]['folds']['source'][0]['norms']
        target=make_target(h,k,norms=norms)
        if len(rows)!=1800*k:raise ValueError('Full current actual R10 required')
        data=precision(rows,k,human_matrix=target.matrix,iterations=200,seed=0)
        if data['conditions']!=[list(g) for g in target.groups]:raise ValueError('Human/native condition order differs')
        data['classes']=protocol['tasks'][task]['classes'];data['readout_eligible']=entry['readout_eligible']
        data['figure']=figure(task,data,output);tasks[task]=data
    result=dict(schema='current_reference_R10_native_sampling_review_v1',status='verified',tasks=tasks,
        binding={n:dict(path=str(p),sha256=sha(p)) for n,p in (('protocol',protocol_path),('bank',bank_path))},
        code_sha256={n:sha(ROOT/n) for n in ('behavioral/research/native_stream_precision.py','tools/review_current_R10_sampling.py')},
        acceptance_changed=False,model_selection_performed=False,human_uncertainty_reestimated=False,
        observation_calibration_uncertainty_estimated=False,goal_complete=False)
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('protocol','bank','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.protocol,a.bank,a.output);print(json.dumps(dict(status=r['status'])))
