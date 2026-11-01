"""Diagnose locked spike-derived class evidence against actual presented images.

TEST labels/human means are diagnostic only: this tool fits no parameter,
selects no checkpoint and changes no native schedule. These previously used
images are not a fresh final evaluation. Evidence argmax is not a Wang choice.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import spearmanr
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from behavioral.pilot.common import read,write,sha


def relation(x,y):
    x,y=np.asarray(x),np.asarray(y)
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return None
    value=float(spearmanr(x,y).statistic)
    return value if np.isfinite(value) else None


def audit(banks,human,output):
    banks,human,output=Path(banks).resolve(),Path(human).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every evidence diagnostic')
    groups=defaultdict(list)
    with (human/'trials.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):groups[row['task'],row['source_id'],float(row['noise_level'])].append(row)
    output.mkdir(parents=True);result=dict(schema='locked_case_TEST_evidence_diagnostic_v1',cases={},
        human_trials_sha256=sha(human/'trials.csv'),code_sha256=sha(__file__),parameter_fitting=False,
        checkpoint_selection=False,TEST_used_to_tune=False,wang_choices_simulated_here=False,
        human_fit_accepted=False,scope='Full previously used noisy TEST stimuli; clean/noisy visual TRAIN nominated mappings already locked. Evidence argmax is a readout diagnostic, not a Wang or human fit.')
    for task in ('3class','4class'):
        for case in ('original','physical_initial','trained'):
            root=banks/(task+'-'+case);m=read(root/'manifest.json')
            capsule=FrozenCaseEvidenceCapsule(root,sha(root/'manifest.json'),task,m['identity']['checkpoint_sha256'])
            e=capsule.arrays['causal-kernel']['test_noisy'];score=e.mean(axis=1)
            unique=(score==score.max(axis=1,keepdims=True)).sum(axis=1)==1
            choices=np.where(unique,score.argmax(axis=1),-1);ordered=np.sort(score,axis=1);gap=ordered[:,-1]-ordered[:,-2]
            samples=capsule.samples['test_noisy'];k=len(capsule.classes);records=[]
            for i,row in enumerate(samples):
                h=groups[task,row['source_id'],row['noise_level']]
                if (len(h)!=20 or len({r['subject_id'] for r in h})!=20
                        or any(int(r['true_label_vision'])!=row['label'] or r['pilot_valid']!='True' for r in h)):
                    raise ValueError('Human/stimulus/class identity or20subject coverage changed')
                records.append(dict(row,evidence_choice=int(choices[i]),correct=bool(choices[i]==row['label']),
                    zero_evidence=bool(not np.any(e[i])),evidence_gap=float(gap[i]),strength=float(score[i].mean()),
                    human_accuracy=float(np.mean([r['correct']=='True' for r in h])),
                    human_DT=float(np.mean([float(r['decision_time_s']) for r in h])),
                    human_RT=float(np.mean([float(r['reaction_time_s']) for r in h])),
                    human_C=float(np.mean([float(r['confidence_0_100']) for r in h]))))
            noise_metrics={}
            for noise in (.68,.74,.8,.86,.92):
                ids=[i for i,r in enumerate(records) if r['noise_level']==noise]
                cm=[[int(sum(choices[i]==c and records[i]['label']==label for i in ids)) for c in range(-1,k)] for label in range(k)]
                noise_metrics[str(noise)]=dict(n=len(ids),evidence_accuracy=float(np.mean([records[i]['correct'] for i in ids])),
                    recall=[float(np.mean([records[i]['correct'] for i in ids if records[i]['label']==label])) for label in range(k)],
                    response_frequencies=[float(np.mean(choices[ids]==c)) for c in range(-1,k)],
                    confusion_matrix=cm,confusion_columns=['unresolved',*capsule.classes],
                    zero_evidence=sum(records[i]['zero_evidence'] for i in ids),human_accuracy=float(np.mean([records[i]['human_accuracy'] for i in ids])),
                    mean_strength=float(np.mean([records[i]['strength'] for i in ids])),mean_gap=float(np.mean(gap[ids])))
            relations={}
            for feature in ('strength','evidence_gap'):
                x=np.array([r[feature] for r in records]);xc=x.copy()
                for label in range(k):
                    for noise in (.68,.74,.8,.86,.92):
                        ids=[i for i,r in enumerate(records) if r['label']==label and r['noise_level']==noise];xc[ids]-=x[ids].mean()
                relations[feature]={}
                for target in ('human_accuracy','human_DT','human_RT','human_C'):
                    y=np.array([r[target] for r in records]);yc=y.copy()
                    for label in range(k):
                        for noise in (.68,.74,.8,.86,.92):
                            ids=[i for i,r in enumerate(records) if r['label']==label and r['noise_level']==noise];yc[ids]-=y[ids].mean()
                    relations[feature][target]=dict(raw_spearman=relation(x,y),within_class_noise_spearman=relation(xc,yc))
            name=task+'-'+case;path=output/(name+'_image_summaries.json');write(path,records)
            value=dict(task=task,case=case,classes=list(capsule.classes),identity=m['identity'],manifest_sha256=sha(root/'manifest.json'),
                mapping_sha256=capsule.cases['causal-kernel']['mapping_sha256'],images=len(e),
                noisy_evidence_accuracy=float(np.mean([r['correct'] for r in records])),
                zero_evidence=sum(r['zero_evidence'] for r in records),
                unique_evidence_trajectories=len({hashlib.sha256(a.tobytes()).hexdigest() for a in e}),
                by_noise=noise_metrics,diagnostic_human_relations=relations,
                image_summary_path=str(path),image_summary_sha256=sha(path))
            result['cases'][name]=value
            print(json.dumps({key:value[key] for key in ('task','case','noisy_evidence_accuracy','zero_evidence','unique_evidence_trajectories')}),flush=True)
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('banks','human','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();audit(a.banks,a.human,a.output)
