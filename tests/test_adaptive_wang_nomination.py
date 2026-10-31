from copy import deepcopy
import pytest
from decision.extended import ExtendedCircuit
from tools.nominate_adaptive_wang import select_new


def fixture():
    proposals=[dict(id=f'adaptive-{i:02d}',circuit=ExtendedCircuit(tau_nmda_ms=110.+i).to_dict(),acquisition=9.-i) for i in range(9)]
    rows=[dict(id=p['id'],setting=dict(circuit=p['circuit']),eligible_gates=[.75] if i in (1,2) else [],distance_from_original=1.) for i,p in enumerate(proposals)]
    rows.insert(0,dict(id='repeat-original',setting=dict(circuit=ExtendedCircuit().to_dict()),eligible_gates=[0.],distance_from_original=0.))
    return proposals,rows


def test_old_reference_and_unqualified_high_acquisition_are_not_new_optimization_wins():
    proposals,rows=fixture()
    assert [r['id'] for r in select_new(rows,proposals)]==['adaptive-01','adaptive-02']
    for r in rows:r['eligible_gates']=[]
    assert select_new(rows,proposals)==[]


def test_nomination_cannot_substitute_unmeasured_circuit_parameters():
    proposals,rows=fixture();rows=deepcopy(rows)
    rows[2]['setting']['circuit']['inhibition_scale']=.9
    with pytest.raises(ValueError,match='Measured circuit differs'):select_new(rows,proposals)
