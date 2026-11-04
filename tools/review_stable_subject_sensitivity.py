"""Rebuild original ownTRAIN choices and independently replay all shuffles."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_k]='1'
from pathlib import Path
from collections import defaultdict
import argparse,csv,hashlib,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha
from tools.kaggle_parallel_vision import write_json


def review(report_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent subject-consistency review')
    cpu,tick=time.process_time(),time.monotonic();report=read(report_path);reg=read(report['registration']['path'])
    if bind(report['registration']['path'])!=report['registration'] or sha(ROOT/'tools/audit_stable_subject_sensitivity.py')!=reg['source_sha256']:
        raise ValueError('Registered audit source changed')
    protocol=read(reg['protocol']['path'])
    if bind(reg['protocol']['path'])!=reg['protocol'] or sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:
        raise ValueError('Original observations/protocol changed')
    checked={}
    for task,saved in report['tasks'].items():
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0);sources=set(fold['train_ids']);rows=[]
        with Path(protocol['dataset']['trials_path']).open(encoding='utf-8-sig',newline='') as stream:
            for r in csv.DictReader(stream):
                if r['task']!=task or r['source_id'] not in sources:continue
                if r['valid_choice']!='True':raise ValueError('No choice trimming or imputation')
                rows.append(r)
        people=sorted({r['subject_id'] for r in rows});lookup={}
        for r in rows:
            key=r['source_id'],float(r['noise_level']),people.index(r['subject_id'])
            if key in lookup:raise ValueError('Duplicated original participant/stimulus')
            lookup[key]=(int(r['choice_vision'])==int(r['true_label_vision']),int(r['true_label_vision']))
        spec=saved['source_metadata']
        if bind(spec['path'])!=spec or bind(saved['private_replay']['path'])!=saved['private_replay']:raise ValueError('Private replay bytes changed')
        samples=read(spec['path']);a=np.array([[lookup[r['source_id'],r['noise_level'],j][0] for j in range(20)] for r in samples],dtype=np.uint8)
        if len(rows)!=saved['human_rows'] or a.size!=len(rows):raise ValueError('Original full ownTRAIN coverage differs')
        assignment={}
        for label in range(int(task[0])):
            members={r['source_id'] for r in samples if r['label']==label}
            order=sorted(members,key=lambda s:hashlib.sha256(('goal30-person-consistency-seed0|'+s).encode()).hexdigest())
            assignment.update({s:i%2 for i,s in enumerate(order)})
        h=np.array([assignment[r['source_id']] for r in samples])
        with np.load(saved['private_replay']['path'],allow_pickle=False) as z:
            if not np.array_equal(a,z['correct']) or not np.array_equal(h,z['halves']):raise ValueError('Original person/image alignment differs')
            orders=z['orders'].copy()
        if orders.shape!=(200,len(samples),20) or not np.all(np.sort(orders,axis=2)==np.arange(20)):
            raise ValueError('Shuffle removed/duplicated a response or crossed image boundaries')
        mean_image=a.mean(axis=1);left=[];right=[]
        for j in range(20):
            left.append(sum(float(a[i,j])-float(mean_image[i]) for i in range(len(a)) if h[i]==0)/sum(h==0))
            right.append(sum(float(a[i,j])-float(mean_image[i]) for i in range(len(a)) if h[i]==1)/sum(h==1))
        cov=sum(x*y for x,y in zip(left,right))/20
        corr=cov/np.sqrt(sum(x*x for x in left)/20*sum(y*y for y in right)/20)
        actual_accuracies=[sum(int(a[i,j]) for i in range(len(a)))/len(a) for j in range(20)]
        sd=float(np.std(actual_accuracies));null=[]
        # Different implementation: gather all persisted permutations first,
        # then average each person's residual over disjoint source halves.
        perm=np.take_along_axis(a[None,:,:],orders,axis=2)-mean_image[None,:,None]
        for p in perm:
            l=np.sum(p[h==0],axis=0)/np.count_nonzero(h==0);r=np.sum(p[h==1],axis=0)/np.count_nonzero(h==1)
            null.append(float(l@r/20))
        np.testing.assert_allclose(null,saved['within_image_permutation_covariances'],rtol=0,atol=1e-12)
        np.testing.assert_allclose([cov,corr,sd],[saved['observed'][n] for n in ('cross_source_half_covariance','split_half_correlation','person_accuracy_sd')],rtol=0,atol=1e-12)
        p=(1+sum(x>=cov for x in null))/201.;eligible=bool(p<=.025 and sd>=.03 and corr>=.5)
        if p!=saved['Monte_Carlo_p_one_sided'] or eligible!=saved['eligible_for_registered_person_heterogeneity_control']:
            raise ValueError('Original information gate changed')
        checked[task]=dict(status='verified',human_rows=len(rows),people=20,person_accuracy_sd=sd,
            split_half_correlation=float(corr),Monte_Carlo_p_one_sided=p,person_accuracy_range=[min(actual_accuracies),max(actual_accuracies)],
            eligible_for_registered_person_heterogeneity_control=eligible)
    result=dict(schema='independent_subject_sensitivity_source_consistency_review_v30',status='verified',producer=bind(report_path),registration=report['registration'],
        tasks=checked,original_held_outcomes_not_used=True,all200shuffle_histograms_and_statistics_verified=True,
        original_human_human_margins_unchanged=True,no_new_native_paths_or_model_fit=True,review_source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('report','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.report,a.output);print(json.dumps(dict(status=r['status'],tasks=r['tasks'])))
