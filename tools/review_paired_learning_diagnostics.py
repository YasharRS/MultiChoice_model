"""Recompute reported visual-TRAIN diagnostics from independently checked spikes.

SciPy LSQR directly replays the declared RidgeClassifier objective; a separate
exact normal-equation solution quantifies solver sensitivity. No TEST or human
observations, SNN learning or new checkpoint selection enter this audit.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse.linalg import lsqr
from behavioral.pilot.common import read,write,sha
from bridge.paired_learning_data import load_case

LEVELS=(0.,.68,.74,.8,.86,.92)


def partition(rows):
    clean=[(i,r) for i,r in enumerate(rows) if r['noise_level']==0]
    fit=[];valid=[];probe=[]
    for c in range(3):
        group=sorted(((i,r) for i,r in clean if r['label']==c),
            key=lambda v:hashlib.sha256(('0|'+v[1]['source_id']).encode()).hexdigest())
        cut=int(np.ceil(.2*len(group)))
        valid.extend(r['source_id'] for _,r in group[:cut])
        fit.extend(r['source_id'] for _,r in group[cut:])
        probe.extend(i for i,_ in group[cut:cut+50])
    if set(fit)&set(valid):raise ValueError('Diagnostic source split overlap')
    return fit,valid,np.array(probe,dtype=int)


def records(scores,totals,rows,valid):
    result=[];source_set=set(valid)
    for noise in LEVELS:
        ids=np.array([i for i,r in enumerate(rows) if r['source_id'] in source_set and r['noise_level']==noise])
        truth=np.array([rows[i]['label'] for i in ids]);s=scores[ids]
        unique=(s==s.max(axis=1,keepdims=True)).sum(axis=1)==1
        choice=s.argmax(axis=1)
        recall=[float(np.mean((choice[truth==c]==c)&unique[truth==c])) for c in range(3)]
        result.append(dict(noise=noise,n=len(ids),recall=recall,balanced_accuracy=float(np.mean(recall)),
            zero_activity=int(np.sum(np.asarray(totals[ids].sum(axis=1)).ravel()==0))))
    return result


def recompute(data):
    rows=data['rows'];totals=data['matrices']['totals']
    if any(r['split']!='train_augmented' for r in rows):raise ValueError('Visual TRAIN only')
    fit,valid,probe=partition(rows);x=totals[probe].toarray()
    y=np.where(np.array([rows[i]['label'] for i in probe])[:,None]==np.arange(3),1.,-1.)
    approximate=[];stops=[]
    for c in range(3):
        value=lsqr(x,y[:,c],damp=np.sqrt(10.),atol=1e-5,btol=1e-5)
        if value[1] not in (0,1,2) or not np.isfinite(value[0]).all():
            raise ValueError('Declared diagnostic LSQR did not converge')
        approximate.append(value[0]);stops.append(dict(stop=int(value[1]),iterations=int(value[2])))
    weights=np.stack(approximate,axis=1)
    exact=np.linalg.solve(x.T@x+10*np.eye(400),x.T@y)
    residual=float(np.linalg.norm((x.T@x+10*np.eye(400))@exact-x.T@y)/max(np.linalg.norm(x.T@y),1e-15))
    if residual>1e-9:raise ValueError('Exact diagnostic Ridge normal equations failed')
    scored=totals@weights;other=totals@exact
    return dict(records=records(scored,totals,rows,valid),exact_solver_records=records(other,totals,rows,valid),
        source_counts=dict(fit=len(fit),validation=len(valid),clean_probe=len(probe)),
        fit_sources_sha256=hashlib.sha256('|'.join(sorted(fit)).encode()).hexdigest(),
        validation_sources_sha256=hashlib.sha256('|'.join(sorted(valid)).encode()).hexdigest(),
        lsqr_status=stops,normal_equation_residual=residual,
        all_TRAIN_argmax_disagreements=int(np.sum(scored.argmax(axis=1)!=other.argmax(axis=1)))),weights


def verify(proof,output):
    proof,output=Path(proof).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep each diagnostic recomputation immutable')
    started=time.monotonic();p=read(proof);inputs=read(p['input_audit']);source=Path(inputs['review'])
    if sha(source)!=p['paired_learning_source_review_sha256'] or sha(source)!=inputs['review_sha256']:
        raise ValueError('Independent learning artifact source changed')
    learning=read(source);cases={}
    for case,arm in (('original',None),('physical_initial','baseline'),('sg','sg'),('class_stdp','stdp')):
        if time.monotonic()-started>=280:raise TimeoutError('Diagnostic audit reached its five-minute budget')
        value,_=recompute(load_case(proof,case,'train_augmented','global_sum'))
        if value['source_counts']!=dict(fit=897,validation=225,clean_probe=150):
            raise ValueError('Recorded diagnostic source coverage differs')
        if arm:
            declared=learning['baseline_diagnostic']['records'] if arm=='baseline' else learning['arms'][arm]['records']
            if len(declared)!=6:raise ValueError('Six declared diagnostic noise conditions required')
            for actual,expected in zip(value['records'],declared):
                for key in ('noise','n','zero_activity'):
                    if actual[key]!=expected[key]:raise ValueError('Reported diagnostic does not reproduce: '+case+'/'+key)
                np.testing.assert_allclose(actual['recall'],expected['recall'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(actual['balanced_accuracy'],expected['balanced_accuracy'],rtol=0,atol=1e-12)
        value['reported_scores_reproduced']=bool(arm);cases[case]=value
    result=dict(schema='independent_paired_learning_visual_diagnostic_replay_v1',status='verified',
        proof_sha256=sha(proof),learning_review_sha256=sha(source),verifier_sha256=sha(__file__),cases=cases,
        TEST_or_human_rows_used=False,checkpoint_nomination_changed=False,wang_simulated=False,
        human_fit_accepted=False,wall_seconds=time.monotonic()-started)
    output.mkdir(parents=True);write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proof','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=verify(a.proof,a.output);print(json.dumps({k:r[k] for k in ('status','wall_seconds')}),flush=True)
