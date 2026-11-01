import pytest

from tools.audit_locked_pooled_choices import compare, jsd_bits, require_alignment, summarize


def fixture_rows(k=3):
    human, native = [], []
    for label in range(k):
        for source in range(10):
            for noise in (.68, .74, .8, .86, .92):
                row = dict(source_id=f"{label}/{source}", noise_level=noise, label=label,
                           choice=label, tie=False, timeout=False)
                native.append(row)
                for subject in range(20):
                    human.append(dict(row, subject_id=str(subject), true_label_vision=label,
                                      choice_vision=label))
    return human, native


def test_jsd_is_bits_not_square_root_and_missing_is_a_response():
    assert jsd_bits([1., 0.], [0., 1.]) == pytest.approx(1.)
    assert jsd_bits([.5, .5], [.5, .5]) == pytest.approx(0.)
    with pytest.raises(ValueError):
        jsd_bits([.5, 0.], [.5, .5])


def test_native_repetitions_do_not_change_balanced_probabilities():
    human, native = fixture_rows()
    h = summarize(human, 3, human=True)
    one = summarize(native, 3)
    ten = summarize(native * 10, 3)
    assert one["response_frequencies"] == pytest.approx(ten["response_frequencies"])
    assert compare(h, ten, 3)["raw_choice_jsd_bits"] == pytest.approx(0)
    require_alignment(human, native, 3, 1)
    require_alignment(human, native * 10, 3, 10)


def test_same_stimulus_and_subject_coverage_cannot_silently_drop_rows():
    human, native = fixture_rows()
    with pytest.raises(ValueError):
        require_alignment(human[1:], native, 3, 1)
    with pytest.raises(ValueError):
        require_alignment(human, native + [native[0]], 3, 1)


def test_timeouts_remain_errors_and_in_confusion_columns():
    human, native = fixture_rows()
    native = [dict(r, choice=-1, timeout=True) for r in native]
    summary = summarize(native, 3)
    assert summary["accuracy"] == 0
    assert summary["timeout_fraction"] == pytest.approx(1.)
    assert summary["unique_fraction"] == 0
    assert compare(summarize(human, 3, human=True), summary, 3)["raw_choice_jsd_bits"] == pytest.approx(1.)
