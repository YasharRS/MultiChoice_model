"""Manually reviewed next experiments from the completed adaptive controls.

Old reference circuits are repeatability controls, never new optimization wins.
Among actually qualified new circuits, use the acquisition registered BEFORE
simulation. This is only a nomination for human-stimulus evaluation, not a fit.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from decision.extended import ExtendedCircuit


def select_new(records,proposals,count=2):
    new={r['id']:r for r in proposals if r['id'].startswith('adaptive-')}
    if len(new)!=9 or len({r['id'] for r in records})!=len(records):
        raise ValueError('Nine distinct registered new circuits and unique actual control records required')
    eligible=[]
    for record in records:
        if record['id'] not in new:continue
        expected=ExtendedCircuit.from_dict(new[record['id']]['circuit'])
        actual=ExtendedCircuit.from_dict(record['setting']['circuit'])
        if actual!=expected:raise ValueError('Measured circuit differs from the registered acquisition point')
        if record['eligible_gates'] and actual!=ExtendedCircuit():eligible.append(record)
    return sorted(eligible,key=lambda r:(-new[r['id']]['acquisition'],r['distance_from_original'],r['id']))[:count]


def nominate(proposals,review,bank,output):
    proposals,review,bank,output=map(lambda p:Path(p).resolve(),(proposals,review,bank,output))
    if output.exists():raise FileExistsError('Keep original constraints and every nomination immutable')
    p,r=read(proposals),read(review)
    if (p['schema']!='constrained_wang_controls_v1' or r['schema']!='intrinsic_control_constraint_review_v1'
            or p['task']!=r['task'] or r['human_fit_evaluated'] or r['neural_image_trials']!=0
            or len(r['records'])!=12):raise ValueError('Completed adaptive controls, not human predictions, required')
    b=read(bank)
    if (sha(bank)!=r['bank_sha256'] or b.get('schema')!='verified_intrinsic_control_dominance_bank_v1'
            or b['status']!='verified' or b['human_fitting_allowed'] is not False or len(b['jobs'])!=1
            or sha(b['native_source_proof'])!=b['native_source_proof_sha256']):
        raise ValueError('Unchanged independently verified native control bank required')
    e=b['jobs'][0];native=read(b['native_source_proof'])
    if (e['task']!=p['task'] or e['native_trials']!=480 or sha(e['endpoint_path'])!=e['endpoint_sha256']
            or native['status']!='verified' or len(native['jobs'])!=1 or native['jobs'][0]['native_trials']!=480):
        raise ValueError('All480 actual native control paths must be independently verified')
    for row in r['records']:
        actual=sorted({v['gate_fraction'] for v in b['registered_views']
            if e['threshold_eligibility'][row['id']+'-'+v['id']][str(float(v['threshold_hz']))]})
        if actual!=row['eligible_gates']:raise ValueError('Review qualification differs from measured native controls')
    for key in ('source_control_bank','source_control_review','source_human_profile'):
        if sha(p[key]['path'])!=p[key]['sha256']:raise ValueError('The pre-simulation acquisition provenance changed')
    chosen=select_new(r['records'],p['candidates'])
    result=dict(r,nominees=chosen,status='qualified_points_require_human_stimulus_screen' if chosen else 'no_new_qualified_adaptive_point',
        parent_constraint_review=dict(path=str(review),sha256=sha(review)),
        adaptive_proposal=dict(path=str(proposals),sha256=sha(proposals)),
        proposal_rule='Only the nine NEW measured circuits; order by pre-simulation sparse constrained-EI acquisition. Repeat-original/qualified/memory settings are controls, never new nominees. Highest-acquisition actual eligible point first; no new human outcome or TEST accuracy used.',
        measured_human_fit_for_new_points=False,goal_achieved=False,no_automatic_submission=True)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proposals','review','bank','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=nominate(a.proposals,a.review,a.bank,a.output)
    print(json.dumps(dict(task=r['task'],status=r['status'],nominees=[x['id'] for x in r['nominees']],new_human_fit=False)))
