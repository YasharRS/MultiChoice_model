import pytest

from tools import wang_accuracy_dt_gap_monitor as monitor
from tools.propose_final_wang_fit import checked, save


def fixture(task, sources, repeats=1):
    k = int(task[0])
    return [dict(index=label * len(monitor.NOISES) * sources + level * sources + source,
                 label=label, noise_level=noise, repeat=rep, choice=label, tie=False, timeout=False,
                 gap_hz=float(2+source))
            for rep in range(repeats) for label in range(k) for level, noise in enumerate(monitor.NOISES)
            for source in range(sources)]


def test_gap_monitor_retains_omissions_without_imputing_winner_gap(tmp_path):
    scope = dict(train_image_ids=list(range(420)), held_image_ids=list(range(420, 540)))
    registration = save(tmp_path/"registration.json", {"tasks":{"3class":{"split":scope}}})
    preflight = save(tmp_path/"preflight.json", {"registration":registration})
    rows = fixture("3class", 8)
    rows[0].update(choice=-1, tie=True, gap_hz=None)
    rows[1].update(choice=-1, timeout=True, gap_hz=99.)
    base = dict(schema=monitor.BANK_SCHEMA, registration=registration, task="3class",
                phase="train40", repeat_ids=[0], image_ids=list(range(120)),
                parameters={"w_plus":1.6}, physical_trial_identity="id")
    measured = save(tmp_path/"eligible.json", dict(base, status="independently_verified_native_bank",
                    native_controls_eligible=True, threshold_hz=25., endpoints=save(tmp_path/"rows.json", rows)))
    excluded = save(tmp_path/"ineligible.json", dict(base, status="native_controls_ineligible",
                    native_controls_eligible=False, threshold_hz=27.5, endpoints=None))
    review = save(tmp_path/"review.json", dict(schema=monitor.REVIEW_SCHEMA, task="3class", registration=registration,
                  raw_human_outcomes_used=False, banks=[measured,excluded]))
    output = tmp_path/"monitor.json"
    pin = monitor.summarize_review(preflight, review, output)
    report = checked(pin)
    cell = report["banks"][0]["raw_train_gap"]["by_class_noise"][0]
    assert cell["paths"] == 8 and cell["unique_decisions"] == 6
    assert cell["ties"] == cell["timeouts"] == 1
    assert cell["winner_rival_gap_hz"]["mean"] == pytest.approx(6.5)
    assert report["banks"][1]["raw_train_gap"] is None
    assert report["human_outcomes_used"] is report["selection_feedback"] is False
    assert monitor.summarize_review(preflight, review, output) == pin


def test_final_scope_excludes_held_and_refuses_duplicate_train_path():
    rows = fixture("4class", 36, repeats=3)
    train_ids = {row["index"] for row in rows if row["index"] % 36 < 28}
    held = set(range(720)) - train_ids
    for row in rows:
        if row["index"] in held:
            row["gap_hz"] = 1e6
    bank = dict(phase="all", repeat_ids=[0,1,2], image_ids=list(range(720)))
    report = monitor.summarize_bank(bank, rows, train_ids, task="4class")
    assert report["overall"]["paths"] == 560*3
    assert report["overall"]["winner_rival_gap_hz"]["mean"] == pytest.approx(15.5)
    with pytest.raises(ValueError, match="duplicate"):
        monitor.summarize_bank(bank, rows+[rows[0]], train_ids, task="4class")
