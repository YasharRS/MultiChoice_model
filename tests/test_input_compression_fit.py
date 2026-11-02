from copy import deepcopy
import pytest
from tools.fit_input_compression import select_train
from tools.review_input_compression import independent_selection, gain_control


def case(total, *, jsd=.1, accuracy=.1, c=1., g=1., reference=False):
    return dict(status='converged', train_signature='same_training_only',
        training=dict(total=total, choice_jsd=jsd, accuracy_mae=accuracy),
        specification=dict(condition='unchanged', relative_sigma=0., seed=20261102) if reference
            else dict(contrast_fraction=c, gain_fraction=g))


def test_joint_selection_has_separate_choice_guards_and_independent_replay():
    cases = dict(unchanged=case(1., reference=True), better=case(.8, c=.25),
        tradeoff=case(.1, jsd=.2, c=.0625), failed=dict(case(.01), status='failed_calibration'))
    assert select_train(cases)['selected'] == independent_selection(cases) == 'better'
    assert not select_train(cases)['held_outcomes_used']
    changed = deepcopy(cases); changed['better']['training']['accuracy_mae'] = .102
    assert select_train(changed)['selected'] == independent_selection(changed) == 'unchanged'
    changed['unchanged']['status'] = 'failed_calibration'
    assert select_train(changed)['selected'] is None and independent_selection(changed) is None


def test_equal_scores_prefer_unchanged_then_less_compression():
    cases = dict(unchanged=case(1., reference=True), compressed=case(1.-1e-13, c=.0625))
    assert select_train(cases)['selected'] == independent_selection(cases) == 'unchanged'
    cases.update(quarter=case(.5, c=.25, g=.5), sixteenth=case(.5, c=.0625, g=.5))
    assert select_train(cases)['selected'] == independent_selection(cases) == 'quarter'


def test_gain_only_control_matches_same_total_input_not_classification_rank():
    cases = dict(unchanged=case(1., reference=True), compression=case(.8, c=.0625, g=.5),
                 same_gain=case(.9, c=1., g=.5))
    assert gain_control('compression', cases) == 'same_gain'
    assert gain_control('unchanged', cases) == 'unchanged'
    del cases['same_gain']
    with pytest.raises(ValueError, match='same-total'):
        gain_control('compression', cases)


def test_figure_accepts_the_actual_oof_schema_and_human_interval_dictionary(tmp_path):
    from pathlib import Path
    import json
    from tools.review_input_compression import figure
    root = Path(__file__).resolve().parents[2]
    source = root/'work/pooled_human_fit_20261101/shared_variability_adaptive_comparison_01/comparison.json'
    if not source.exists():
        pytest.skip('Local completed comparison is not a repository test fixture')
    d = json.loads(source.read_text(encoding='utf-8'))['tasks']['3class']
    d = deepcopy(d); d['source']['gain_control'] = d['source']['matched_mean']
    interval = {n: dict(lower=[.4]*5, upper=[.9]*5) for n in ('accuracy', 'DT', 'RT')}
    interval['C'] = dict(lower=[40]*5, upper=[90]*5)
    out = figure('3class', d, interval, tmp_path)
    assert Path(out).stat().st_size > 10000
