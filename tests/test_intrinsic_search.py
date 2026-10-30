"""Bayesian acquisitions consume measured CV reports and respect circuit bounds."""
import json
import numpy as np
import pytest
pytest.importorskip('sklearn')
from behavioral.research.intrinsic_plan import sobol_candidates,PARAMETER_ORDER,BOUNDS
from behavioral.research.intrinsic_search import observations,propose


def report(tmp_path):
    candidates=sobol_candidates();cases=[]
    for candidate in candidates:
        point=np.array(candidate['unit_point']);value=float(np.square(point-.3).mean()+.1)
        cases.append(dict(setting=dict(id=candidate['id'],circuit=candidate['circuit'],gain=32.,contrast=1.,window_ms=500.),
                          aggregate=dict(total=value)))
    value=dict(binding={key:'fixed' for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')},cases=cases)
    path=tmp_path/'coarse.json';path.write_text(json.dumps(value));return path,candidates


def test_acquisition_proposes_distinct_in_domain_full_neural_candidates(tmp_path):
    path,old=report(tmp_path);result=propose([path],count=2,start_index=0)
    assert result['surrogate_only_for_proposals'] and result['full_native_validation_required']
    assert len(result['candidates'])==2
    previous=np.array([p['unit_point'] for p in old])
    proposed=np.array([p['unit_point'] for p in result['candidates']])
    assert np.all((proposed>=0)&(proposed<=1)) and np.linalg.norm(proposed[0]-proposed[1])>.001
    assert np.min(np.linalg.norm(proposed[:,None]-previous[None],axis=2))>.001
    for candidate in result['candidates']:
        values=np.array([candidate['circuit'][key] for key in PARAMETER_ORDER])
        assert np.all(values>=BOUNDS[:,0]) and np.all(values<=BOUNDS[:,1])


def test_different_human_folds_cannot_be_mixed_in_optimization_history(tmp_path):
    path,_=report(tmp_path);value=json.loads(path.read_text());value['binding']['cohort_sha256']='different';second=tmp_path/'changed.json';second.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='different human folds'):observations([path,second])
