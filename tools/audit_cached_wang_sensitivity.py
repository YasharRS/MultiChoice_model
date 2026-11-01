"""Inspect verified native controls at the current fixed decision policy.

No parameter fitting, model nomination or new neural simulations. Five existing
trained-SNN settings are contrasts around case-baseline (gain8); they are not
all one-factor contrasts around the three-class modal gain16 configuration.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,gc,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha,write
from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_protocol import read_rows
from tools.audit_locked_pooled_choices import key,compare,summarize,require_alignment

POLICY=('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')
SETTING_IDS=('case-baseline','case-gain','case-duration','case-recurrence','case-inhibition')


def changes(first,second):
    keys=('gain','contrast','window_ms')
    result={k:[first[k],second[k]] for k in keys if first[k]!=second[k]}
    for k in ('w_plus','inhibition_scale','tau_nmda_ms','background_scale',
              'selective_recurrence_scale','excitatory_tau_ms'):
        if first['circuit'][k]!=second['circuit'][k]:
            result[k]=[first['circuit'][k],second['circuit'][k]]
    if first['mapping_sha256']!=second['mapping_sha256']:
        raise ValueError('A sensory mapping change cannot become a native parameter contrast')
    return result


def native_curve(rows):
    result=[]
    for noise in sorted({float(r['noise_level']) for r in rows}):
        selected=[r for r in rows if float(r['noise_level'])==noise]
        valid=[r for r in selected if int(r['choice'])>=0]
        weights=balanced_weights(valid,False) if valid else []
        def mean(name):
            return float(np.average([r[name] for r in valid],weights=weights)) if valid else None
        result.append(dict(noise_level=noise,unique_fraction=len(valid)/len(selected),
            neural_latency_s=mean('L_s'),winner_runner_gap_hz=mean('gap_hz'),
            n_unique=len(valid),n_paths=len(selected)))
    return result


def human_curve(rows,k):
    result=[]
    for noise in sorted({r['noise_level'] for r in rows}):
        part=[r for r in rows if r['noise_level']==noise]
        row=dict(noise_level=noise)
        for endpoint,field in (('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')):
            valid=[r for r in part if r['valid_'+endpoint]]
            row[endpoint]=float(np.average([r[field] for r in valid],weights=balanced_weights(valid,True)))
        result.append(row)
    return result


def audit_task(task,lock_path,human_root,trials):
    started=time.monotonic();lock=read(lock_path);bank=read(lock['bank']);k=int(task[0])
    if sha(lock['bank'])!=lock['bank_sha256'] or bank['views'][lock['view']]!=lock['view_spec']:
        raise ValueError('Locked source/policy changed')
    if bank['schema']=='control_qualified_intrinsic_image_human_bank_v1':
        from tools.control_image_human_bank_data import load_bank
    elif bank['schema']=='matched_frozen_SNN_Wang_human_bank_v1':
        from tools.frozen_case_human_bank_data import load_bank
    else:raise ValueError('Unsupported bank, no unchecked fallback')
    print('CACHED_SENSITIVITY '+task+' verify native bank',flush=True)
    m,_,natives,_,coverage=load_bank(lock['bank'],human_root)
    policy={p:lock['view_spec'][p] for p in POLICY};records=[];anchor=None;paths={}
    for candidate in SETTING_IDS:
        found=[(i,v) for i,v in enumerate(m['views']) if v.get('snn_case')=='trained'
               and v['setting']['id']==candidate and {p:v[p] for p in POLICY}==policy]
        if len(found)!=1:raise ValueError('Exactly one saved policy per physical parameter setting required')
        index,view=found[0];component=m['components'][view['physical_candidate']]
        if component['snn_case_identity']!=lock['snn_case_identity']:
            raise ValueError('A parameter contrast changed the SNN or physical activation')
        native=natives[index];identities={key(r) for r in native}
        human=[r for r in trials if r['task']==task and key(r) in identities and r['valid_choice']]
        require_alignment(human,native,k,1)
        paths[candidate]={key(r):(r['physical_native_path']['seed'],r['slot']) for r in native}
        if anchor is None:anchor=view['setting']
        records.append(dict(id=candidate,view=index,setting=view['setting'],
            changed_parameters_from_gain8_anchor=changes(anchor,view['setting']),
            current_modal_setting=candidate==lock['view_spec']['setting']['id'],
            source_component=component,
            native=summarize(native,k),choice_diagnostic=compare(summarize(human,k,human=True),summarize(native,k),k),
            native_curve=native_curve(native)))
    baseline=paths['case-baseline']
    if any(value!=baseline for value in paths.values()):
        raise ValueError('Source placement/random streams changed between parameter contrasts')
    del natives;gc.collect()
    print('CACHED_SENSITIVITY '+task+' five paired fixed-policy contrasts verified',flush=True)
    return dict(status='verified_descriptive_sensitivity_not_fit',task=task,classes=lock['snn_case_identity']['classes'],
        lock=dict(path=str(lock_path),sha256=sha(lock_path)),bank=dict(path=lock['bank'],sha256=sha(lock['bank'])),
        fixed_policy=policy,checkpoint_sha256=lock['snn_case_identity']['checkpoint_sha256'],
        humans=summarize(human,k,human=True),human_curve=human_curve(human,k),
        paired_seed_slot_streams_verified=True,coverage=coverage,controls=records,
        native_paths_per_image_per_setting=1,full_stimulus_evaluation=False,
        node_selection_performed=False,observation_fit_performed=False,
        limits=['Adaptive existing150/200image R1 screen; this is not grouped human-fit validation.',
                'Contrast anchor gain8 differs from3class modal gain16; no isolated recurrent effect at gain16 is claimed.',
                'Window changes also move a nonzero fractional availability gate; neural latency is not humanDT/RT.',
                'Means condition on unique neural choices; counts and response coverage are explicit.',
                'Use for failure diagnosis, not for choosing an evaluation-score winner or claiming identified biological parameters.'],
        elapsed_seconds=time.monotonic()-started)


def run(trials_path,human_root,lock_root,output):
    trials_path,human_root,lock_root,output=map(Path,(trials_path,human_root,lock_root,output))
    if output.exists():raise FileExistsError('Keep every sensitivity audit')
    trials=read_rows(trials_path);started=time.monotonic()
    result=dict(schema='cached_fixed_policy_native_parameter_sensitivity_v1',
        operations='Existing verified full-Wang native controls only; no fitting/search/simulation orGPU',
        code_sha256=sha(__file__),trials_path=str(trials_path.resolve()),trials_sha256=sha(trials_path),
        new_native_jobs=0,new_observation_fits=0,goal_complete=False,tasks={})
    for task in ('3class','4class'):
        result['tasks'][task]=audit_task(task,lock_root/f'modal_baseline_{task}_01.json',human_root,trials)
        result['elapsed_seconds']=time.monotonic()-started;write(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('trials','human-root','lock-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.trials,a.human_root,a.lock_root,a.output)
