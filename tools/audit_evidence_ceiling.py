"""Compare exact cached-response collisions with observed human accuracy.

This is an optimistic empirical bound for an input-only decoder of these exact
pooled vectors, not a general information bound for the full SNN. Properly
independent neural randomness cannot recover image distinctions removed by an
identical input vector. Fixed finite random streams can fluctuate around this
expectation; they must not be treated as additional stimulus information.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import write,sha,BASE_RUN
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.diagnostics import frozen_inputs
from bridge.evidence import encoded


def collision_bound(array,labels,k):
    groups=collections.defaultdict(lambda:np.zeros(k,dtype=int))
    for row,label in zip(array,labels):groups[hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()][label]+=1
    return dict(unique_vectors=len(groups),n=len(labels),optimistic_observed_accuracy_bound=float(sum(v.max() for v in groups.values())/len(labels)))


def audit(human_root,output,threshold_proof=None):
    human_root,output=map(Path,(human_root,output))
    if output.exists():raise FileExistsError('Keep evidence audits immutable')
    result=dict(schema='observed_representation_ceiling_v1',human_cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        diagnostics_only=True,no_model_training_or_selection=True,records=[],
        caution='Optimistic same-dataset classification bound for exact pooled vectors. Per-noise bounds grant separate label lookup and do not prove one shared TRAIN-learned decoder can attain all of them. The joint bound groups identical inputs across all five noises. Neither is a universal SNN information bound or generalization guarantee. No class information may enter from image identity, labels or random-stream slot placement.')
    if threshold_proof:result['threshold_proof_sha256']=sha(threshold_proof)
    for task in ('3class','4class'):
        old,_,source=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task);human=load_rows(human_root,task);k=int(task[0])
        stimuli={(r['source_id'],r['noise_level']):r for r in old['samples']['test_noisy']}
        for row in human:
            sample=stimuli[row['source_id'],row['noise_level']]
            if row['true_label_vision']!=sample['label']:raise ValueError('Human/image class mapping differs')
        settings=[2.] if threshold_proof is None else [.5,1.,2.,4.]
        for threshold in settings:
            if threshold_proof:
                from bridge.threshold_data import load_threshold_cache
                loaded=load_threshold_cache(threshold_proof,task,threshold,'test_noisy');arrays=loaded['arrays'];samples=loaded['samples']
            else:arrays={name:values['test_noisy'] for name,values in old['arrays'].items()};samples=old['samples']['test_noisy']
            for representation in ('global_sum','global_presence','regional_sum'):
                key='regional_sum' if representation=='regional_sum' else 'global_sum'
                bound=collision_bound(encoded(arrays[key],representation),np.array([s['label'] for s in samples]),k)
                accuracy=float(np.mean([r['correct'] for r in human]))
                result['records'].append(dict(task=task,threshold=threshold,noise=None,scope='all_five_noise_levels_jointly',representation=representation,
                    human_accuracy=accuracy,human_minus_bound=accuracy-bound['optimistic_observed_accuracy_bound'],**bound))
            for noise in (.68,.74,.8,.86,.92):
                ids=[i for i,s in enumerate(samples) if s['noise_level']==noise];labels=np.array([samples[i]['label'] for i in ids])
                h=[r for r in human if r['noise_level']==noise]
                if len(h)!=20*len(ids) or len({r['subject_id'] for r in h})!=20:raise ValueError('Human image coverage differs')
                human_accuracy=float(np.mean([r['correct'] for r in h]))
                for representation in ('global_sum','global_presence','regional_sum'):
                    key='regional_sum' if representation=='regional_sum' else 'global_sum';x=encoded(arrays[key][ids],representation)
                    bound=collision_bound(x,labels,k)
                    result['records'].append(dict(task=task,threshold=threshold,noise=noise,scope='per_noise_oracle_upper_bound',representation=representation,
                        checkpoint_sha256=source['checkpoint_sha256'],human_accuracy=human_accuracy,human_trials=len(h),
                        human_minus_bound=human_accuracy-bound['optimistic_observed_accuracy_bound'],**bound))
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--human-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threshold-proof',type=Path)
    a=p.parse_args();r=audit(a.human_root,a.output,a.threshold_proof)
    print(json.dumps([v for v in r['records'] if v['representation']=='regional_sum']))
