"""Compare converged human CV fits across independently verified Wang banks."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha


def collect(round_id,parts,output):
    output=Path(output)
    if output.exists():raise FileExistsError('A search comparison is immutable')
    records=[];inputs={};bindings={};comparators={}
    for task in ('3class','4class'):
        for part in parts:
            proof_path=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-'+part)/'verified/comparison.json'
            proof=read(proof_path)
            if proof['status']!='verified':raise ValueError('Every native bank must be independently verified')
            root=ROOT.parent/'work/iterative_human_fit'/round_id/'cpu'/task/part
            path=root/'result.json';result=read(path)
            inputs[str(path.resolve())]=sha(path);inputs[str(proof_path.resolve())]=sha(proof_path)
            if result['status']=='no_fittable_circuit_candidate':continue
            if result['status']!='complete' or result['bank_sha256']!=sha(proof_path):raise ValueError('Incomplete or changed fit/native provenance')
            path=root/'refined/comparison.json';refined=read(path);inputs[str(path.resolve())]=sha(path)
            current={key:refined['binding'][key] for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')}
            if task in bindings and bindings[task]!=current:raise ValueError('Cross-stage human data, folds or objectives differ')
            bindings[task]=current;comparators[task]=dict(original=result['original'],null=result['noise_only_null']['aggregate'],human_bounds=result['registered_human_bounds'])
            for case in refined['cases']:
                if case['status']!='converged' or 'aggregate' not in case:continue
                expected={(kind,i) for kind in ('source','subject') for i in range(5)}
                if {(f['grouping'],f['fold']) for f in case['folds']}!=expected or len(case['folds'])!=10:
                    raise ValueError('A final CV case must contain all ten distinct source/subject folds')
                if any(f['status']!='converged' for f in case['folds']):raise ValueError('Nonconverged fit cannot enter final ranking')
                for key,value in case['aggregate'].items():
                    actual=float(np.mean([f['validation'][key] for f in case['folds']]))
                    if not np.isclose(value,actual,rtol=1e-12,atol=1e-12):raise ValueError('CV score differs from retained fold evidence')
                records.append(dict(task=task,part=part,setting=case['setting'],threshold_hz=case['threshold_hz'],confidence=case['confidence'],
                    aggregate=case['aggregate'],cv_report_sha256=sha(path),proof_sha256=sha(proof_path)))
    result=dict(schema='intrinsic_search_comparison_v1',round_id=round_id,parts=parts,inputs=inputs,bindings=bindings,cases=records,tasks={},
        goal_complete=False,scope='Internal source and subject CV over fixed search stimuli; full noisy/repeated confirmation remains required.')
    for task in ('3class','4class'):
        available=sorted([r for r in records if r['task']==task],key=lambda r:r['aggregate']['total'])
        if not available:result['tasks'][task]=dict(status='no_converged_candidate');continue
        best=available[0];reference=comparators[task];metrics=('choice_jsd','time_quantile','confidence_quantile')
        result['tasks'][task]=dict(status='search_subset_only',best=best,**reference,
            within_human_bounds={m:best['aggregate'][m]<=reference['human_bounds'][m] for m in metrics},
            better_than_null=best['aggregate']['total']<reference['null']['total'],
            better_than_original=reference['original'] is not None and best['aggregate']['total']<reference['original']['aggregate']['total'])
    output.mkdir(parents=True);write(output/'comparison.json',result)
    fields=['task','part','candidate','threshold_hz','confidence','w_plus','inhibition_scale','tau_nmda_ms','background_scale','selective_recurrence_scale','excitatory_tau_ms',
        'total','choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile']
    with (output/'candidates.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in records:
            circuit=dict(selective_recurrence_scale=1.,excitatory_tau_ms=20.)
            circuit.update(row['setting']['circuit'])
            flat=dict(task=row['task'],part=row['part'],candidate=row['setting']['id'],threshold_hz=row['threshold_hz'],confidence=row['confidence'],**row['aggregate'])
            flat.update({name:circuit[name] for name in fields if name in circuit});writer.writerow(flat)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--parts',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=collect(a.round_id,a.parts,a.output);print(json.dumps(dict(tasks={k:dict(candidate=v.get('best',{}).get('setting',{}).get('id'),within_human_bounds=v.get('within_human_bounds')) for k,v in r['tasks'].items()})))
