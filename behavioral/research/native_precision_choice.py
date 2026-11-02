"""Empirical R3 native outcomes: three actual paths, never generated answers."""
from __future__ import annotations
import numpy as np
from behavioral.research.drive_time_native_choice import require,score,pilot_gate
from behavioral.research.case_locked_readout import require_row_policy


def empirical_R3(rows,samples,indices,k,policy):
    require(len(rows)==3*len(indices),'Exactly three actual native rows per image required')
    require(indices==sorted(set(indices)),'Unique sorted original images required')
    expected={(i,r) for i in indices for r in (0,1,2)};seen={};paths=set();streams={i:set() for i in indices}
    result=np.zeros((len(samples),k+2));setting=None
    for row in rows:
        key=row['index'],row['repeat'];require(key in expected and key not in seen,'Missing/duplicate/unregistered native repetition')
        i,r=key;sample=samples[i];native=row['physical_native_path'];require_row_policy(row,policy)
        require(row['split']=='test_noisy' and row['native_seed']==2026110201
            and all(row[n]==sample[n] for n in ('source_id','label','noise_level')),'Native sample/seed/split alignment differs')
        require(native['version']==1 and native['seed']==row['native_seed'] and native['slot']==row['slot']
            and native['batch']==row['batch'],'Actual physical path metadata differs')
        physical=native['ref'],native['version'],native['batch'],native['slot'],native['seed']
        require(physical not in paths,'A physical path cannot supply two repetitions');paths.add(physical)
        streams[i].add((native['seed'],native['slot']))
        # Only descriptive candidate IDs differ between the cached and new stages.
        current={n:v for n,v in row['setting'].items() if n!='id'}
        if setting is None:setting=current
        require(current==setting and row['candidate']==row['setting']['id'],'Changing parameters is not Monte Carlo replication')
        choice,tie,timeout=row['choice'],row['tie'],row['timeout']
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool and -1<=choice<k
            and int(choice>=0)+int(tie)+int(timeout)==1,'Class/tie/timeout must be one actual disjoint outcome')
        result[i,choice if choice>=0 else k if tie else k+1]+=1/3
        seen[key]=row
    require(set(seen)==expected and all(len(s)==3 for s in streams.values()),'Same-image R3 requires three distinct actual seed/slot streams')
    return result,seen


def paired_R3(candidate,reference,samples,indices,k,policy):
    new,lookup=empirical_R3(candidate,samples,indices,k,policy)
    old,paired=empirical_R3(reference,samples,indices,k,policy)
    keys=('source_id','label','noise_level','slot','native_seed','repeat','split',
        'threshold_hz','readout_gate_fraction','readout_rule','readout_dwell_ms','readout_margin_hz')
    require(set(lookup)==set(paired),'Reference coverage differs')
    for key,row in lookup.items():require(all(row[n]==paired[key][n] for n in keys),'Unpaired actual reference stream/readout')
    return new,old


def score_R3(counts,p,samples):
    result=score(counts,p,samples);mass=counts.sum(axis=1);ids=np.flatnonzero(mass>0);k=counts.shape[1]
    recall=[]
    for label in range(k):
        use=[i for i in ids if samples[i]['label']==label]
        recall.append(float(np.average(p[use,label],weights=mass[use])) if use else None)
    result.update(native_expected_recall=recall,native_expected_balanced_accuracy=float(np.mean(recall))
        if all(v is not None for v in recall) else None,
        legacy_argmax_recall_is_diagnostic=True,
        probabilities_are_empirical_native_outcome_frequencies_not_Wang_input=True)
    return result


def R3_gate(candidate,reference,k,readout_eligible):
    # Preserve the old screening guard and also require actual repeat-level recall.
    return bool(pilot_gate(candidate,reference,k,readout_eligible)
        and candidate['native_expected_balanced_accuracy'] is not None
        and candidate['native_expected_balanced_accuracy']>1/k
        and all(v is not None and v>0 for v in candidate['native_expected_recall']))
