"""OwnTRAIN class/noise choice residuals versus actual sensory input; no fit."""
from pathlib import Path
from collections import defaultdict
import argparse, json, sys, time
import numpy as np
from scipy.special import rel_entr
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.score_goal33_native_point import read,bind,bound,prepare as old_prepare
from tools.score_class_shared_coupling import prepare as new_prepare
from tools.kaggle_parallel_vision import write_json
from behavioral.pilot.observation import make_native


def cells(data,task,classes):
    target=data['target']; native=make_native(data['rows'],len(classes))
    if target.groups!=native.groups:raise ValueError('Human/native conditions changed')
    k=len(classes);result=[];grouped=defaultdict(list)
    for r in data['rows']:grouped[float(r['noise_level']),int(r['label'])].append(r)
    for i,(noise,label) in enumerate(target.groups):
        rows=grouped[noise,label];rates=np.array([r['input_mean_hz'] for r in rows],float)
        true=rates[:,label]; other=np.max(np.delete(rates,label,axis=1),axis=1)
        positive=rates.max(axis=1)>0;ordered=np.sort(rates,axis=1)
        unique=positive & (ordered[:,-1]>ordered[:,-2])
        evidence_choice=np.where(unique,np.argmax(rates,axis=1),-1)
        h=target.matrix[i];m=native.matrix[i];mid=.5*(h+m)
        jsd=float(np.sum(.5*rel_entr(h,mid)+.5*rel_entr(m,mid))/np.log(2))
        # R1, balanced images: the class-conditional empirical counts must
        # reproduce the already certified native probability matrix exactly.
        counts=np.bincount([r['choice'] if r['choice']>=0 else k if r['tie'] else k+1 for r in rows],minlength=k+2)
        np.testing.assert_allclose(m,counts/counts.sum(),rtol=0,atol=1e-12)
        result.append(dict(task=task,label=int(label),class_name=classes[label],noise=float(noise),
            native_paths=len(rows),human_accuracy=float(h[label]),Wang_accuracy=float(m[label]),
            accuracy_error=float(m[label]-h[label]),choice_jsd=jsd,
            human_response_frequencies=h.tolist(),Wang_response_frequencies=m.tolist(),
            input_mean_argmax_accuracy=float(np.mean(evidence_choice==label)),
            true_class_input_Hz=float(true.mean()),strongest_other_input_Hz=float(other.mean()),
            mean_correct_minus_other_Hz=float(np.mean(true-other)),
            mean_total_sensory_Hz=float(rates.sum(axis=1).mean()),zero_mean_input_paths=int(np.sum(~positive)),
            input_prefers_correct_but_Wang_wrong=int(sum(e==label and r['choice']!=label for e,r in zip(evidence_choice,rows))),
            input_prefers_wrong_but_Wang_correct=int(sum(e!=label and r['choice']==label for e,r in zip(evidence_choice,rows))),
            ties=int(sum(r['tie'] for r in rows)),timeouts=int(sum(r['timeout'] for r in rows))))
    np.testing.assert_allclose(np.mean([abs(r['accuracy_error']) for r in result]),data['models']['candidate']['accuracy_mae'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(np.mean([r['choice_jsd'] for r in result]),data['models']['candidate']['choice_jsd'],rtol=0,atol=1e-12)
    return result


def run(registration,review,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve each diagnostic')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);verified=read(review)
    if verified['status']!='verified' or verified['registration']!=bind(registration) or verified['held_human_outcomes_read']:
        raise ValueError('Independently reviewed actual ownTRAIN wave required')
    handoff=bound(verified['handoff']);records=[]
    protocol=bound(reg['protocol'])
    for task in ('3class','4class'):
        parent=bound(reg['families'][task]['parent_measurement'])
        data=old_prepare(reg['prior_Ax_objective']['path'],parent['native_bank']['path'],parent['reference_bank']['path'],task,parent['parameter_key'])
        c=cells(data,task,protocol['tasks'][task]['classes'])
        records.append(dict(task=task,name='fixed_best_parent',actual_measurement=reg['families'][task]['parent_measurement'],cells=c))
        for r in verified['records']:
            if r['task']!=task:continue
            data=new_prepare(registration,handoff['native_bank']['path'],handoff['reference_bank']['path'],task,r['parameter_key'])
            c=cells(data,task,protocol['tasks'][task]['classes'])
            records.append(dict(task=task,name='adaptive_trial_'+str(r['trial_index']),actual_measurement=r['result'],
                                measured_status=r['status'],failed_guards=r['failed_choice_guards'],cells=c))
    result=dict(schema='goal34_ownTRAIN_class_noise_current_localization',status='verified_diagnostic_no_fit',
        registration=bind(registration),actual_wave_review=bind(review),source=bind(__file__),models=records,
        interpretation='Mean sensory argmax is a diagnostic only, not a classifier input or fitted decision model. Its disagreement with Wang localizes stages without proving SNN information absent. R1 cell estimates are noisy. All classes/noises retained; original held figures are not training targets.',
        new_fits=0,new_native_paths=0,held_human_outcomes_read=False,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','review','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.review,a.output)
    for m in r['models']:
        if m['name']!='fixed_best_parent':continue
        print(json.dumps(dict(task=m['task'],worst_accuracy_cells=sorted(m['cells'],key=lambda v:abs(v['accuracy_error']),reverse=True)[:4])))
