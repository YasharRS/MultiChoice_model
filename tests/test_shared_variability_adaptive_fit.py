import json
import pytest
from behavioral.pilot.common import sha
from tools.fit_shared_variability_adaptive import own_bank,preserve_initial


def test_shared_native_bank_cannot_give_a_fold_another_fold_proposal():
    context=dict(cases={'unchanged':{},'initial':{}},own_adaptive_candidates=[dict(id='own-stochastic'),dict(id='own-mean')],
        own_allowed_candidates=['unchanged','initial','own-stochastic','own-mean'])
    native={n:dict(proof=n) for n in [*context['own_allowed_candidates'],'foreign-proposal']}
    actual=own_bank(context,native)
    assert set(actual)==set(context['own_allowed_candidates']) and 'foreign-proposal' not in actual
    bad=dict(context,own_allowed_candidates=context['own_allowed_candidates']+['foreign-proposal'])
    with pytest.raises(ValueError,match='this context'):own_bank(bad,native)


def test_completed_and_failed_initial_calibrations_are_preserved_byte_identically(tmp_path):
    good=tmp_path/'good.json';good.write_text(json.dumps(dict(status='converged',cache_key='actual-TRAIN')))
    failed=tmp_path/'failed.json';failed.write_text(json.dumps(dict(status='failed_calibration',cache_key='actual-TRAIN',error='confidence objective regressed')))
    context=dict(cases={name:dict(path=str(path),sha256=sha(path)) for name,path in [('good',good),('failed',failed)]})
    out=tmp_path/'adaptive';preserve_initial(context,out)
    assert (out/'good.json').read_bytes()==good.read_bytes()
    assert (out/'failed.json').read_bytes()==failed.read_bytes()
    with pytest.raises(FileExistsError):preserve_initial(context,out)
    failed.write_text('{}')
    with pytest.raises(ValueError,match='fit changed'):preserve_initial(context,tmp_path/'changed')
