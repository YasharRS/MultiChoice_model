"""Metadata/physical-path scope audit only: do not repeat a closed exact control."""
from pathlib import Path
from datetime import datetime,timezone
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import BASE,read,bind
from tools.kaggle_parallel_vision import write_json


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Historical evidence changed')
    return read(spec['path'])


def audit(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve scope audit')
    seal_path=ROOT/'research/INPUT_COMPRESSION_REVIEW_20261102.json';seal=read(seal_path)
    bank=bound(seal['native_bank']);comparison=bound(seal['evidence'])
    if bank['status']!='verified' or seal['status']!='reviewed_no_accepted_human_fit':raise ValueError('Closed independent control review required')
    cache_path=BASE/'cached_ON_readouts_01/preparation.json';cache=read(cache_path)
    arm=next(a for a in cache['arms'] if a['task']=='4class' and a['arm']=='protected20')
    if bind(arm['endpoint']['path'])!=arm['endpoint']:raise ValueError('Current exact reference changed')
    current=[json.loads(x) for x in Path(arm['endpoint']['path']).read_text().splitlines()]
    repeat0={r['index']:r for r in current if r['repeat']==0};policy=arm['policy'];base=current[0]['setting'].copy();base.pop('id')
    verified=[]
    for candidate in (c for c in bank['candidates'] if c['task']=='4class'):
        spec=dict(path=candidate['endpoint_path'],sha256=candidate['endpoint_sha256'])
        if bind(spec['path'])!=spec:raise ValueError('Historical actual native paths changed')
        rows=[json.loads(x) for x in Path(spec['path']).read_text().splitlines()]
        model=candidate['candidate'].copy();fraction=model.pop('input_compression');model.pop('id')
        if model!=base or fraction['gain_fraction']!=1. or fraction['contrast_fraction'] not in (.5,.25,.0625):
            raise ValueError('Historical control is another model scope')
        if candidate['decision_readout']!=policy:raise ValueError('Current policy was not tested; explicit replay registration needed')
        if len(rows)!=720 or {r['index'] for r in rows}!=set(range(720)) or any(r['repeat']!=0 for r in rows):raise ValueError('Incomplete original R1 control')
        for row in rows:
            actual=dict(rule=row['readout_rule'],threshold_hz=row['threshold_hz'],margin_hz=row['readout_margin_hz'],
                        dwell_ms=row['readout_dwell_ms'],gate_fraction=row['readout_gate_fraction'])
            if actual!=policy or row['setting']!=candidate['candidate']:raise ValueError('Actual metadata differs from declared model/readout')
            if row['index'] in repeat0:
                ref=repeat0[row['index']]
                if any(row[n]!=ref[n] for n in ('slot','source_id','label','noise_level','native_seed','repeat','split')):
                    raise ValueError('Current reference is not the same physical image/slot/seed stream')
        verified.append(dict(contrast_fraction=fraction['contrast_fraction'],endpoint=spec,
            exact_current_policy=True,exact_current_head_input_circuit=True,physical_reference_repeat0_streams=len(repeat0),
            actual_R1_paths=len(rows),old_control_eligible=candidate['readout_eligible']))
    if len(verified)!=3:raise ValueError('Every closed K4 compression condition required')
    result=dict(schema='exact_K4_compression_current_readout_scope_v30',status='closed_control_already_tested_exact_current_policy',
        recorded_at=datetime.now(timezone.utc).isoformat(),historical_seal=bind(seal_path),historical_native_bank=seal['native_bank'],
        historical_behavioral_review=seal['evidence'],current_reference=bind(cache_path),current_policy=policy,conditions=verified,
        source0_scope='Historical review covers all original five-source and five-subject ownTRAIN selections; all retained unchanged reference.',
        historical_K4_result=seal['tasks']['4class'],
        action='Do not replay/rescore/resubmit unchanged compression under the already reviewed exact policy. Choose a different specifically justified question.',
        human_outcomes_read=False,fit_performed=False,new_native_paths=0,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    r=audit(BASE/'K4_compression_current_policy_audit_01.json');print(json.dumps(dict(status=r['status'],conditions=len(r['conditions']))))
