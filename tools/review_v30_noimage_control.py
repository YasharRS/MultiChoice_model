"""Independent nested arithmetic means for the original noise-only control.

No model training, new benchmark, human-data trimming, or held evaluation.
Subject/source/repetition balancing is reconstructed by explicit nested means.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.v30_native_behavior_inputs import inputs,read,bind
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from tools.kaggle_parallel_vision import write_json

FIELDS={'DT':('decision_time_s','valid_DT'),'RT':('reaction_time_s','valid_RT'),'C':('confidence_0_100','valid_C')}


def flag(value):
    if isinstance(value,str):
        if value.lower() not in ('true','false','1','0'):raise ValueError('Explicit original validity flag required')
        return value.lower() in ('true','1')
    return bool(value)


def nested_means(rows,field,mask):
    cells=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in rows:
        if not flag(row.get('source_context_valid',True)) or not flag(row.get(mask,True)):continue
        value=float(row[field])
        if not math.isfinite(value) or (not 0<=value<=100 if field=='confidence_0_100' else value<=0):continue
        group=float(row['noise_level']),int(row['true_label_vision'])
        cells[group][row['subject_id']][row['source_id']].append(value)
    result={}
    for group,people in cells.items():
        subjects=[]
        for sources in people.values():
            subjects.append(sum(sum(v)/len(v) for v in sources.values())/len(sources))
        result[group]=sum(subjects)/len(subjects)
    return result


def review(choices,choice_review,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent control replay')
    cpu,tick=time.process_time(),time.monotonic();producer,proof=read(choices),read(choice_review)
    if proof['status']!='verified' or proof['producer']!=bind(choices):raise ValueError('Independent native choice scope must be verified first')
    _,_,_,_,contexts=inputs(producer['registration']['path'],producer['bank_root']);checks=[]
    for task,context in contexts.items():
        k=int(task[0]);rows=[r for r in context['train'] if flag(r.get('source_context_valid',True))]
        human=response_counts(rows,True,k);noises=sorted({g[0] for g in human});control={};mapping={}
        means={n:nested_means(rows,*spec) for n,spec in FIELDS.items()}
        for noise in noises:
            groups=[(noise,label) for label in range(k)]
            if any(g not in human or any(g not in values for values in means.values()) for g in groups):
                raise ValueError('Missing observed control condition cannot receive a valid complete score')
            distribution=[sum(human[g][c] for g in groups)/k for c in range(k+2)]
            mapping[str(float(noise))]=dict(choice=distribution,**{n:sum(v[g] for g in groups)/k for n,v in means.items()})
            for g in groups:control[g]=distribution
        scalar=scalar_metrics(human,control,k)
        raw={n:scalar[n] for n in ('choice_jsd','accuracy_mae')}
        for name,key in [('DT','DT_mean_mae_s'),('RT','RT_mean_mae_s'),('C','C_mean_mae')]:
            raw[key]=sum(abs(value-mapping[str(g[0])][name]) for g,value in means[name].items())/len(means[name])
        saved=producer['noimage_TRAIN_controls'][task]
        for noise,entry in mapping.items():
            actual=saved['training_mapping'][noise]
            if max(abs(a-b) for a,b in zip(entry['choice'],actual['choice']))>1e-12:
                raise ValueError('Independent balanced no-image response frequencies differ')
            if any(abs(entry[n]-actual[n])>1e-10 for n in FIELDS):
                raise ValueError('Independent subject/source-balanced arithmetic control mean differs')
        if any(abs(v-saved['raw'][n])>1e-10 for n,v in raw.items()):raise ValueError('Independent original no-image error differs')
        checks.append(dict(task=task,status='verified',human_rows=len(context['train']),pilot_TRAIN_signature=context['pilot_TRAIN_signature'],
            raw=raw,noise_only_mapping=mapping,independent_nested_subject_source_repetition_means=True))
    result=dict(schema='independent_v30_noise_only_TRAIN_control_review',status='verified',choices=bind(choices),choice_review=bind(choice_review),
        checks=checks,review_source=bind(__file__),held_human_outcomes_read=False,new_model_fits=0,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('choices','choice-review','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.choices,a.choice_review,a.output);print(json.dumps(dict(status=r['status'],tasks=len(r['checks']))))
