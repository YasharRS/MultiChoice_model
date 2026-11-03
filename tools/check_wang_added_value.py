"""Independent arithmetic replay; do not import producer metrics/decoders."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,sys,time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json

def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Preserved input changed')
    return read(b['path'])

def check(review_path,output):
    cpu,tick=time.process_time(),time.monotonic();review_path,output=map(Path,(review_path,output))
    if output.exists():raise FileExistsError('Keep every review')
    review=read(review_path);reg=bound(review['registration']);bank=bound(reg['native_bank']);inputs=bound(reg['inputs']);protocol=bound(reg['protocol'])
    if review['status']!='verified_diagnostic_only' or review['held_human_outcomes_read']:raise ValueError('Unfitted TRAIN diagnostic required')
    maxerr=0.;checks=0;physical_paths=0
    for task,spec in reg['tasks'].items():
        k=int(task[0]);entry=next(e for e in bank['jobs'] if e['task']==task)
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Actual native endpoints changed')
        info=bound(inputs['tasks'][task]);samples=info['features']['samples'];n=len(samples);native=np.zeros((n,k+2),int);seen=set()
        for line in Path(entry['endpoint_path']).read_text().splitlines():
            if not line.strip():continue
            r=json.loads(line);i=r['index'];key=i,r['repeat'];p=r['physical_native_path']
            if key in seen or not 0<=i<n or not 0<=r['repeat']<10 or p['seed']!=2026110201 or p['version']!=1:raise ValueError('Duplicate or nonreference native repetition')
            if any(r[f]!=samples[i][f] for f in ('source_id','label','noise_level')):raise ValueError('Input alignment differs')
            if r['setting']!=spec['reference_candidate']:raise ValueError('Reference parameters differ')
            col=r['choice'] if r['choice']>=0 else k if r['tie'] else k+1
            native[i,col]+=1;seen.add(key)
        if seen!={(i,r) for i in range(n) for r in range(10)} or not np.all(native.sum(1)==10):raise ValueError('Incomplete actual R10')
        physical_paths+=len(seen);native=native/10.
        b=spec['capsule_manifest'];cap=FrozenCaseEvidenceCapsule(Path(b['path']).parent,b['sha256'],task,spec['identity']['checkpoint_sha256'])
        e=cap.arrays['causal-kernel']['test_noisy'];ticks=np.rint(np.linspace(500,10500,31)).astype(int);widths=np.diff(ticks)
        z=np.einsum('ntk,t->nk',e,widths);winner=np.zeros_like(native);fraction=np.zeros_like(native)
        # Integer tick widths differ from producer's ms widths by one common
        # factor; both decoders must be exactly invariant to that factor.
        for i,row in enumerate(z):
            if row.sum()==0:winner[i,-1]=fraction[i,-1]=1.;continue
            fraction[i,:k]=row/row.sum();at=np.flatnonzero(row==row.max())
            winner[i,int(at[0]) if len(at)==1 else k]=1.
        for context in info['contexts']:
            rec=next(r for r in review['records'] if r['task']==task and r['context']==context['name'])
            fold=next(f for f in protocol['tasks'][task]['folds'][context['grouping']] if f['fold']==context['fold'])
            if rec['ownTRAIN_signature']!=context['train_signature'] or fold['train_signature']!=context['train_signature'] or sha(context['targets']['path'])!=context['targets']['sha256']:
                raise ValueError('OwnTRAIN grouping/targets changed')
            with np.load(context['targets']['path'],allow_pickle=False) as a:counts=a['full'].copy()
            mass=counts.sum(1);ids=np.flatnonzero(mass>0)
            for name,q in (('native',native),('winner',winner),('fraction',fraction)):
                curves=[]
                for noise in sorted({samples[i]['noise_level'] for i in ids}):
                    for c in range(k):
                        ix=[i for i in ids if samples[i]['noise_level']==noise and samples[i]['label']==c]
                        den=mass[ix].sum();h=np.r_[counts[ix].sum(0)/den,[0,0]];m=np.sum(q[ix]*mass[ix,None],axis=0)/den
                        middle=(h+m)/2;js=.5*np.sum(rel_entr(h,middle)+rel_entr(m,middle))/np.log(2.)
                        curves.append(dict(choice_jsd=float(js),accuracy_mae=float(abs(h[c]-m[c])),human_accuracy=float(h[c]),model_accuracy=float(m[c]),tie_fraction=float(m[k]),timeout_fraction=float(m[k+1])))
                for f in ('choice_jsd','accuracy_mae','human_accuracy','model_accuracy','tie_fraction','timeout_fraction'):
                    error=abs(float(np.mean([v[f] for v in curves]))-rec['metrics'][name][f]);maxerr=max(maxerr,error);checks+=1
                    if error>1e-12:raise ValueError('Independent choice aggregation differs')
    if len(review['records'])!=20 or physical_paths!=12600:raise ValueError('Both tasks/all contexts/full reference required')
    result=dict(status='verified',schema='independent_Wang_added_value_TRAIN_arithmetic_review_v1',
        recorded_at=datetime.now(timezone.utc).isoformat(),producer=bind(review_path),reviewer=bind(__file__),
        original_inputs_rehashed=True,independent_decoder_and_KL_replay=True,metric_checks=checks,
        actual_paths_recounted=physical_paths,max_absolute_error=maxerr,
        held_human_outcomes_read=False,new_fits=0,new_native_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_ledger=bind(review_path),Wang_added_value_established=False,
        scope='Unfitted ownTRAIN choice diagnostics only; matched calibrated dynamic no-Wang comparison and held evaluation pending.',
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.review,a.output);print(json.dumps(r))
