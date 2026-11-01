"""TRAIN-only finite-repeat planning forecast; never an acceptance rescaling.

An ideal predictor is assumed to equal empirical TRAIN human choice probabilities
for each image/noise. Conditional multinomial draws approximate1/3/10independent
native paths. They are not Wang simulations and do not model reused RNG streams.
"""
from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read,sha,write
from behavioral.research.pooled_protocol import read_rows,training_signature


def forecast(cubes,source_counts,repeats,iterations=200,seed=0):
    rng=np.random.default_rng(seed);target=[];predicted=[]
    k=len(cubes)
    for cube,count in zip(cubes,source_counts):
        p=cube[rng.integers(len(cube),size=(iterations,count))]
        draws=rng.multinomial(repeats,p)/repeats
        target.append(p.mean(axis=1));predicted.append(draws.mean(axis=1))
    target=np.stack(target,axis=2).reshape(iterations,-1,k)
    predicted=np.stack(predicted,axis=2).reshape(iterations,-1,k)
    mid=.5*(target+predicted)
    jsd=np.mean(np.sum(.5*rel_entr(target,mid)+.5*rel_entr(predicted,mid),axis=2),axis=1)/np.log(2)
    labels=np.tile(np.arange(k),cubes[0].shape[1]);loc=np.arange(len(labels))
    accuracy=np.mean(abs(target[:,loc,labels]-predicted[:,loc,labels]),axis=1)
    return dict(jsd=jsd,accuracy_mae=accuracy)


def run(protocol_path,output):
    if Path(output).exists():raise FileExistsError('Keep planning forecasts immutable')
    protocol=read(protocol_path);rows=read_rows(protocol['dataset']['trials_path'])
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Human rows changed')
    tasks={}
    for task,spec in protocol['tasks'].items():
        k=len(spec['classes']);h=[r for r in rows if r['task']==task];records=[]
        for grouping in ('source','subject'):
            field='source_id' if grouping=='source' else 'subject_id'
            for fold in spec['folds'][grouping]:
                train=[r for r in h if r[field] in fold['train_ids']]
                if training_signature(train)!=fold['train_signature']:raise ValueError('Wrong TRAIN observations')
                held=[r for r in h if r[field] in fold['validation_ids']]
                counts=[len({r['source_id'] for r in held if r['true_label_vision']==c}) for c in range(k)]
                observed=defaultdict(list)
                for r in train:
                    if r['valid_choice']:observed[r['source_id'],r['noise_level']].append(r['choice_vision'])
                cubes=[]
                for c in range(k):
                    sources=sorted({r['source_id'] for r in train if r['true_label_vision']==c})
                    noise=sorted({r['noise_level'] for r in train});cube=np.zeros((len(sources),len(noise),k))
                    for i,source in enumerate(sources):
                        for j,n in enumerate(noise):
                            choices=observed[source,n]
                            if not choices:raise ValueError('Missing TRAIN source/noise observations')
                            cube[i,j]=np.bincount(choices,minlength=k)/len(choices)
                    cubes.append(cube)
                for repeats in (1,3,10):
                    values=forecast(cubes,counts,repeats,seed=20261101+fold['fold'])
                    records.append(dict(grouping=grouping,fold=fold['fold'],native_R_assumed=repeats,
                        train_signature=fold['train_signature'],draws=200,
                        ideal_choice_jsd_mean=float(values['jsd'].mean()),
                        ideal_choice_jsd_95=float(np.quantile(values['jsd'],.95)),
                        ideal_accuracy_mae_mean=float(values['accuracy_mae'].mean()),
                        registered_human_jsd_margin=fold['norms']['choice_jsd'],
                        registered_human_accuracy_margin=fold['accuracy_margin']))
        tasks[task]=records
    result=dict(schema='train_only_native_sampling_planning_v1',tasks=tasks,
        protocol_path=str(Path(protocol_path).resolve()),protocol_sha256=sha(protocol_path),code_sha256=sha(__file__),
        threshold_or_acceptance_changed=False,model_fitted=False,actual_new_neural_repeats=0,
        note='Conditional empirical TRAIN probabilities and independent multinomial paths are planning assumptions, not measurements of Wang probabilities or a replacement for actual R10. No validation response is used to estimate probabilities.')
    write(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('protocol','output'):parser.add_argument('--'+n,type=Path,required=True)
    a=parser.parse_args();r=run(a.protocol,a.output)
    print(json.dumps({t:{str(n):float(np.mean([x['ideal_choice_jsd_mean'] for x in rows if x['grouping']=='source' and x['native_R_assumed']==n])) for n in (1,3,10)} for t,rows in r['tasks'].items()}))
