"""Independently rebuild ownTRAIN choice counts; never fit or read held scores."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.fit_pooled_observation import read_native
from tools.review_incumbent_wang_refinement import response_matrix
from tools.kaggle_parallel_vision import write_json


def review(report,output):
    tick,cpu=time.monotonic(),time.process_time();report,output=Path(report).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent TRAIN review')
    p=read(report);regspec=p['registration']
    if sha(regspec['path'])!=regspec['sha256']:raise ValueError('Registered source changed')
    reg=read(regspec['path'])
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Bound producer/reviewer source changed')
    nb=p['native_bank']
    if sha(nb['path'])!=nb['sha256']:raise ValueError('Verified native bank changed')
    bank=read(nb['path']);scope=reg['branches'][p['branch']]
    if (bank['status']!='verified' or bank['jobs_manifest_sha256']!=scope['jobs']['sha256']
            or len(p['cases'])!=scope['candidate_comparisons']):raise ValueError('Native comparison scope differs')
    rb=reg['reference_native_bank']
    if sha(rb['path'])!=rb['sha256']:raise ValueError('Original reference bank changed')
    oldbank=read(rb['path'])
    spec=p['protocol']
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Original protocol changed')
    protocol=read(spec['path']);humans=read_rows(protocol['dataset']['trials_path']);checked=[]
    for c in p['cases']:
        task=c['task'];k=int(task[0]);fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        candidate=next(x for x in bank['candidates'] if x['candidate']['id']==c['candidate']['id'])
        if p['branch']=='visual_W0':reference=next(x for x in oldbank['jobs'] if x['task']==task)
        else:reference=next(x for x in bank['candidates'] if x['candidate']['id']!=c['candidate']['id'])
        for arm,entry in (('reference',reference),('candidate',candidate)):
            if c[arm+'_endpoint']!=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']):raise ValueError('Foreign native reference/candidate')
        if c['native_controls_eligible']!=bool(reference['readout_eligible'] and candidate['readout_eligible']):raise ValueError('Native nominal-control eligibility differs')
        if c['original_human_human_margins']!=fold['human_human_margins']:raise ValueError('Original endpoint margins changed')
        full=[r for r in humans if r['task']==task and r['source_id'] in set(fold['train_ids'])]
        train=[r for r in full if r['source_id'] in set(c['pilot_source_ids'])]
        if training_signature(full)!=c['original_ownTRAIN_signature'] or training_signature(train)!=c['pilot_TRAIN_signature']:raise ValueError('Changed or foreign TRAIN split')
        groups,h=response_matrix(train,True,k);records={};streams={}
        for arm in ('reference','candidate'):
            endpoint=c[arm+'_endpoint']
            if sha(endpoint['path'])!=endpoint['sha256']:raise ValueError('Native actual endpoint file changed')
            rows=[r for r in read_native(endpoint['path']) if r['index'] in set(c['image_indices']) and r['repeat'] in (0,1,2)]
            if len(rows)!=c['native_paths_per_arm'] or len({(r['index'],r['repeat']) for r in rows})!=len(rows):raise ValueError('Incomplete or duplicated R3 support')
            streams[arm]={(r['index'],r['repeat']):tuple(r[n] for n in ('slot','source_id','label','noise_level','native_seed')) for r in rows}
            ng,m=response_matrix(rows,False,k)
            if ng!=groups:raise ValueError('Different stimulus/condition groups')
            middle=(m+h)/2
            value=dict(choice_jsd=float(np.mean(np.sum(.5*rel_entr(h,middle)+.5*rel_entr(m,middle),axis=1))/np.log(2)),
                accuracy_mae=float(np.mean([abs(h[i,label]-m[i,label]) for i,(_,label) in enumerate(groups)])),
                max_response_bias=float(np.max(abs(h[:,:k].mean(0)-m[:,:k].mean(0)))),tie_fraction=float(m[:,k].mean()),timeout_fraction=float(m[:,k+1].mean()))
            if any(abs(value[n]-c[arm+'_metrics'][n])>1e-12 for n in value):raise ValueError('Independent response/frequency/accuracy matrix differs')
            records[arm]=value
        if streams['reference']!=streams['candidate']:raise ValueError('Actual paired physical input streams differ')
        guards={n:records['candidate'][n]-records['reference'][n]<=1e-12 for n in records['reference']}
        passed=c['native_controls_eligible'] and all(guards.values())
        if guards!=c['choice_guards'] or passed!=c['eligible_for_matched_TRAIN_observer_calibration']:raise ValueError('Original gate threshold or decision changed')
        checked.append(dict(task=task,context='source_0',candidate_id=c['candidate']['id'],choice_guards={n:bool(v) for n,v in guards.items()},
            native_controls_eligible=c['native_controls_eligible'],eligible_for_matched_TRAIN_observer_calibration=bool(passed),
            original_human_human_margins_unchanged=c['original_human_human_margins']==fold['human_human_margins']))
    result=dict(schema='independent_native_source0_choice_TRAIN_verification_v29',status='verified',producer_report=dict(path=str(report),sha256=sha(report)),
        registration=p['registration'],reviewer_sha256=sha(__file__),checked=checked,candidates_passing_choiceguards=sum(x['eligible_for_matched_TRAIN_observer_calibration'] for x in checked),
        observer_fit_or_joint_score_performed=False,held_human_outcomes_used=False,whole_pipeline_or_final_R10_promotion=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.report,a.output);print(json.dumps(dict(status=r['status'],eligible=r['candidates_passing_choiceguards']))))
