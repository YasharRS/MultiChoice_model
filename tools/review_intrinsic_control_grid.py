"""Filter actual circuit constraints; nominate diverse points, not human optima."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.extended_plan import PARAMETER_ORDER,BOUNDS
from decision.extended import ExtendedCircuit


def shortlist(rows):
    eligible=[r for r in rows if r['eligible_gates']]
    if not eligible:return []
    first=min(eligible,key=lambda r:(r['distance_from_original'],r['id']))
    if len(eligible)==1:return [first]
    point=np.array(first['unit_point'])
    second=max((r for r in eligible if r['id']!=first['id']),
               key=lambda r:(float(np.linalg.norm(np.array(r['unit_point'])-point)),-r['distance_from_original'],r['id']))
    return [first,second]


def review(bank,output):
    bank,output=map(Path,(bank,output))
    if output.exists():raise FileExistsError('Do not overwrite the measured constraint review')
    proof=read(bank)
    if proof['schema']!='verified_intrinsic_control_dominance_bank_v1' or proof['status']!='verified' or proof['human_fitting_allowed'] is not False:
        raise ValueError('Actual verified full-neuron control-only bank required')
    entry=proof['jobs'][0]
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256'] or entry['native_trials']!=480:raise ValueError('Control outcomes changed or incomplete')
    settings={r['setting']['physical_candidate_id']:r['setting'] for r in read_endpoints(entry['endpoint_path'])}
    baseline=np.array([getattr(ExtendedCircuit(),key) for key in PARAMETER_ORDER]);records=[]
    for name,setting in settings.items():
        original=dict(setting,id=name)
        for key in ('physical_candidate_id','readout_rule','readout_gate_fraction','readout_margin_hz'):original.pop(key,None)
        vector=np.array([setting['circuit'][key] for key in PARAMETER_ORDER]);checks=[]
        for view in proof['registered_views']:
            h=str(float(view['threshold_hz']))
            alias=name+'-'+view['id'];blank=entry['background_crossings'][alias][h];preferred=entry['preferred_controls'][alias][h]
            checks.append(dict(threshold_hz=view['threshold_hz'],gate_fraction=view['gate_fraction'],background_crossings=blank,preferred=preferred,eligible=blank<=1 and preferred['eligible']))
        records.append(dict(id=name,setting=original,checks=checks,eligible_gates=sorted({r['gate_fraction'] for r in checks if r['eligible']}),
            eligible_readouts=[{key:r[key] for key in ('threshold_hz','gate_fraction')} for r in checks if r['eligible']],
            unit_point=((vector-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])).tolist(),
            distance_from_original=float(np.linalg.norm((vector-baseline)/(BOUNDS[:,1]-BOUNDS[:,0])))))
    nominees=shortlist(records)
    result=dict(schema='intrinsic_control_constraint_review_v1',task=entry['task'],status='qualified_points_require_human_stimulus_screen' if nominees else 'no_qualified_compensation',
        bank_sha256=sha(bank),records=records,nominees=nominees,eligible_parameters=sum(bool(r['eligible_gates']) for r in records),
        proposal_rule='Closest technically qualified compensation to original; second maximizes parameter-space separation for exploration. No human score is used or asserted.',
        human_fit_evaluated=False,neural_image_trials=0,no_automatic_submission=True,full_human_fit_acceptance_met=False,goal_achieved=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=review(a.bank,a.output);print(json.dumps(dict(status=r['status'],eligible=r['eligible_parameters'],nominees=[n['id'] for n in r['nominees']])))
