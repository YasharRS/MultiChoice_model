import copy
import pytest
from tools.screen_collapsing_readout import inner_blocks, choice_metrics


def observations():
    return [dict(subject_id='s', source_id=f'{label}-{i}', noise_level=noise,
        true_label_vision=label, choice_vision=label, decision_time_s=.5,
        reaction_time_s=1., confidence_0_100=70.)
        for label in range(3) for i in range(6) for noise in (.68, .92)]


def test_inner_source_blocks_preserve_all_noises_and_ignore_response_values():
    rows = observations(); blocks = inner_blocks(rows, 3)
    assert len(set.union(*blocks)) == 18 and sum(map(len, blocks)) == 18
    for block in blocks:
        assert {int(s.split('-')[0]) for s in block} == {0, 1, 2}
        assert all(sum(r['source_id'] == s for r in rows) == 2 for s in block)
    changed = copy.deepcopy(rows)
    for row in changed:
        row.update(choice_vision=0, confidence_0_100=0., reaction_time_s=4.)
    assert inner_blocks(changed, 3) == blocks
    changed.append(dict(changed[0], true_label_vision=2))
    with pytest.raises(ValueError, match='change its true class'):
        inner_blocks(changed, 3)


def test_choice_screen_counts_omissions_and_excludes_unseen_sources():
    train = observations(); native = [dict(source_id=r['source_id'], noise_level=r['noise_level'],
        label=r['true_label_vision'], choice=-1, tie=False, timeout=True, L_s=None, gap_hz=None) for r in train]
    norms = dict(choice_jsd=.1, DT=.1, RT=.2, C=5.)
    result = choice_metrics(train, native, norms, 3)
    assert result['choice_jsd'] == 1. and result['accuracy_mae'] == 1.
    native.append(dict(native[0], source_id='HELD', choice=1, timeout=False, L_s=.5, gap_hz=10.))
    assert choice_metrics(train, native, norms, 3) == result
