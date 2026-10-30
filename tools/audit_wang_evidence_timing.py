"""Localize upstream evidence errors versus Wang choices using verified traces."""
from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.protocol import contrast
from bridge.evidence_capsule import EvidenceCapsule


def integral_choice(e,boundaries,stop):
    e=np.asarray(e,dtype=float);boundaries=np.asarray(boundaries,dtype=float)
    if e.shape[0]!=30 or boundaries.shape!=(31,) or np.any(np.diff(boundaries)<=0) or np.any(e<0) or not np.isfinite(e).all():raise ValueError('Thirty ordered nonnegative physical evidence bins required')
    exposure=np.clip(np.minimum(stop,boundaries[1:])-boundaries[:-1],0,None);scores=exposure@e
    unique=scores.max()>1e-12 and np.count_nonzero(np.isclose(scores,scores.max(),rtol=1e-8,atol=1e-12))==1
    return dict(choice=int(scores.argmax()) if unique else -1,zero=bool(scores.max()<=1e-12),
        integrated_hz_ms=scores.tolist(),window_fraction=float(exposure.sum()/(boundaries[-1]-boundaries[0])))


def audit(jobs,proof,output,selected_fits=()):
    jobs,proof,output=map(Path,(jobs,proof,output))
    if output.exists():raise FileExistsError('Keep timing diagnostics immutable')
    manifest=read(jobs);bank=read(proof)
    if bank['status']!='verified':raise ValueError('Exact verified native bank required')
    native=read(bank['native_source_proof']) if 'native_source_proof' in bank else bank
    if native is not bank and (sha(bank['native_source_proof'])!=bank['native_source_proof_sha256'] or native['status']!='verified'):
        raise ValueError('Gated readout/native proof lineage differs')
    if native['jobs_manifest_sha256']!=sha(jobs):raise ValueError('Exact verified native jobs required')
    selected={}
    for path in selected_fits:
        fitted=read(path);refined=read(Path(path).parent/'refined/comparison.json')
        if fitted['status']!='complete' or fitted['bank_sha256']!=sha(proof) or refined['binding']['bank_sha256']!=sha(proof):raise ValueError('Selected native fit lineage differs')
        if fitted['task'] in selected:raise ValueError('Duplicate selected task fit')
        selected[fitted['task']]={(c['setting']['id'],c['threshold_hz']) for c in refined['cases'] if c.get('status')=='converged'}
    result=dict(schema='wang_evidence_timing_audit_v1',status='complete',tasks={},native_bank_sha256=sha(proof),code_sha256=sha(__file__),
        retraining=False,parameters_selected=False,visual_test_labels_scope='Diagnostic localization only; no visual map or circuit is trained/selected by this audit',
        scope='Integrated additional sensory drive is a diagnostic comparator, not proof of the universal information in the SNN. One native path/image is insufficient for precise image choice probabilities.',
        readout_views_are_not_neural_repetitions=True,selected_fit_sha256={str(p):sha(p) for p in selected_fits})
    for job in manifest['jobs']:
        task=job['tasks'][0];entry=next(j for j in bank['jobs'] if j['task']==task)
        if selected and task not in selected:continue
        if entry['status']!='verified' or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Neural readouts changed')
        source=Path(job['evidence_origin_manifest'])
        if sha(source)!=job['evidence_origin_manifest_sha256']:raise ValueError('Fixed evidence bank changed')
        capsule=EvidenceCapsule(source.parent,sha(source),task,job['expected_checkpoint_sha256'][task]);groups=defaultdict(list)
        for row in read_endpoints(entry['endpoint_path']):
            if selected and (row['candidate'],row['threshold_hz']) not in selected[task]:continue
            if row['phase'] in ('background_control','rotating_control','repeat_check') or row['noise_level']<=0:continue
            setting=row['setting'];e=contrast(capsule.evidence(setting['evidence_case'],row)[None],setting['contrast'])[0]*capsule.gain_hz(setting['evidence_case'],setting['gain'])
            boundaries=np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1;full=integral_choice(e,boundaries,boundaries[-1]);valid=not row['tie'] and not row['timeout'] and row['choice']>=0
            at=None if not valid else integral_choice(e,boundaries,50+1000*row['L_s'])
            groups[row['candidate'],row['threshold_hz']].append(dict(source_id=row['source_id'],noise=row['noise_level'],label=row['label'],native_choice=row['choice'],unique=valid,
                full_input_choice=full['choice'],full_input_zero=full['zero'],at_decision=at))
        summaries=[]
        for (candidate,h),rows in groups.items():
            chosen=[r for r in rows if r['unique']];n=len(rows);full_correct=[r for r in rows if r['full_input_choice']==r['label']]
            discarded=[r for r in full_correct if r['native_choice']!=r['label'] or not r['unique']]
            summaries.append(dict(candidate=candidate,threshold_hz=h,n=n,native_accuracy=float(np.mean([r['unique'] and r['native_choice']==r['label'] for r in rows])),
                full_input_accuracy=float(np.mean([r['full_input_choice']==r['label'] for r in rows])),unique_fraction=len(chosen)/n,
                input_correct_native_wrong=len(discarded),input_wrong_native_correct=sum(r['full_input_choice']!=r['label'] and r['unique'] and r['native_choice']==r['label'] for r in rows),
                mean_window_fraction_before_choice=float(np.mean([r['at_decision']['window_fraction'] for r in chosen])) if chosen else None,
                zero_sensory_evidence_before_choice=sum(r['at_decision']['zero'] for r in chosen),
                current_input_choice_differs_from_final=sum(r['at_decision']['choice']>=0 and r['at_decision']['choice']!=r['full_input_choice'] for r in chosen),
                rows=rows))
        result['tasks'][task]=summaries
    output.parent.mkdir(parents=True,exist_ok=True);write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--selected-fits',nargs='*',type=Path,default=[])
    a=p.parse_args();r=audit(a.jobs,a.proof,a.output,a.selected_fits);print(json.dumps(dict(status=r['status'],tasks={task:len(values) for task,values in r['tasks'].items()})))
