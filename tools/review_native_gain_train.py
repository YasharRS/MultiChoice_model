"""Independently replay the quarter-gain TRAIN guard from balanced raw counts.

No held observations, new gain setting or observer calibration is evaluated.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.fit_native_link_observers import binding
from tools.fit_pooled_observation import checked_protocol
from tools.screen_native_gain_train import inputs
from tools.summarize_staged_pooled_fit import manual_choice
from tools.kaggle_parallel_vision import write_json


def source_blocks(train):
    labels=defaultdict(set)
    for row in train:labels[row['source_id']].add(int(row['true_label_vision']))
    if any(len(v)!=1 for v in labels.values()):raise ValueError('Source class changed')
    blocks=[set() for _ in range(5)]
    for label in range(4):
        ids=sorted((s for s,v in labels.items() if v=={label}),key=lambda s:hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
        if len(ids)<5:raise ValueError('Insufficient original source blocks')
        for n,source in enumerate(ids):blocks[n%5].add(source)
    if set.union(*blocks)!=set(labels) or sum(map(len,blocks))!=len(labels):raise ValueError('Source partition differs')
    return blocks


def review(screen,output):
    tick=time.monotonic();cpu=time.process_time();screen,output=Path(screen).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Never overwrite an independent TRAIN review')
    result=read(screen);reg=read(result['registration']['path'])
    if binding(result['registration']['path'])!=result['registration']:raise ValueError('Screen registration changed')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound screen source changed')
    if result['schema']!='K4_native_quartergain_ownTRAIN_guard_v1' or result['held_evaluation_performed'] or result['new_observer_fits']:
        raise ValueError('Wrong TRAIN-only scope')
    protocol=checked_protocol(reg['protocol']['path']);reference,full,quarter,bank=inputs(reg)
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class']
    if len(human)!=14400 or len({r['subject_id'] for r in human})!=20:raise ValueError('Original cohort changed')
    checked=[];eligible=[];metric_checks=0;block_checks=0
    for group in ('source','subject'):
        field='source_id' if group=='source' else 'subject_id'
        for fold in protocol['tasks']['4class']['folds'][group]:
            name=f"{group}_{fold['fold']}";saved=next(r for r in result['contexts'] if r['context']==name)
            train=[r for r in human if r[field] in fold['train_ids']]
            if training_signature(train)!=fold['train_signature'] or saved['TRAIN_signature']!=fold['train_signature']:
                raise ValueError('Original ownTRAIN partition differs')
            subset=lambda rows:[r for r in rows if r['source_id'] in fold['train_ids']] if group=='source' else list(rows)
            new=subset(quarter[name]);groups,_,nm,point=manual_choice(train,new,4)
            recall=np.array([nm[[i for i,g in enumerate(groups) if g[1]==c],c].mean() for c in range(4)])
            # Every class/noise condition has equal weight, independently of image multiplicity.
            unique=float(nm[:,:4].sum(axis=1).mean());technical=float(recall.mean())>.25 and min(recall)>0 and unique>=.8
            score=lambda m:.5*(m['choice_jsd']/fold['norms']['choice_jsd']+m['accuracy_mae']/fold['accuracy_margin'])
            passed=[];controls={}
            for key,allold in [('matched_reference',reference),('same_head_fullgain',full[name])]:
                old=subset(allold);_,_,_,base=manual_choice(train,old,4);changes=[]
                for sources in source_blocks(train):
                    ht=[r for r in train if r['source_id'] in sources]
                    _,_,_,a=manual_choice(ht,[r for r in old if r['source_id'] in sources],4)
                    _,_,_,b=manual_choice(ht,[r for r in new if r['source_id'] in sources],4)
                    changes.append(1-score(b)/score(a) if score(a)>0 else 0.)
                qualified=bool(technical and all(point[m]<=base[m]+1e-12 for m in base) and sum(g>=.05 for g in changes)>=3)
                x=saved['against'][key]
                for metrics,actual in ((x['reference'],base),(x['candidate'],point)):
                    for metric in actual:np.testing.assert_allclose(metrics[metric],actual[metric],rtol=0,atol=1e-10);metric_checks+=1
                np.testing.assert_allclose(changes,x['inner_source_block_relative_gains'],rtol=0,atol=1e-10);block_checks+=5
                np.testing.assert_allclose(recall,x['class_recall'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(unique,x['unique_decision_fraction'],rtol=0,atol=1e-12)
                if qualified!=x['eligible'] or sum(g>=.05 for g in changes)!=x['blocks_ge5percent'] or not x['control_eligible']:
                    raise ValueError('Registered control or qualification differs')
                passed.append(qualified);controls[key]=dict(reference=base,candidate=point,eligible=qualified)
            if all(passed)!=saved['eligible']:raise ValueError('Both controls must qualify, not either one')
            if all(passed):eligible.append(name)
            checked.append(dict(context=name,eligible=all(passed),controls=controls,held_outcomes_used=False))
    if len(checked)!=10 or eligible!=result['eligible_contexts']:raise ValueError('Incomplete/changed qualification policy')
    proof=dict(schema='independent_K4_quartergain_TRAIN_review_v1',status='verified_eligible_contexts' if eligible else 'verified_closed_negative_single_factor',
        screen=binding(screen),registration=result['registration'],native_bank=reg['native_bank'],checked=checked,eligible_contexts=eligible,
        independent_raw_metric_checks=metric_checks,independent_source_block_checks=block_checks,all7200native_paths_verified=True,
        no_held_scoring_or_observer_fitting=True,new_fits=0,new_native_paths=0,original_observations=14400,subjects=20,
        new_process_seconds={'3class':0.,'4class':time.process_time()-cpu},wall_seconds=time.monotonic()-tick,
        prior_ledger=binding(screen),all_prior_costs_retained=True,human_fit_accepted=False,goal_complete=False,source_sha256=sha(__file__))
    write_json(output,proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--screen',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.screen,a.output);print(json.dumps({k:r[k] for k in ('status','eligible_contexts','independent_raw_metric_checks','independent_source_block_checks')}))
