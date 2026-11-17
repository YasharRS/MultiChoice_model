"""Controller contracts for repeat-wise gains and staged trial histories."""

import pytest

from behavioral.research.roshan_native_protocol import make_protocol
from decision.synaptic_precision import SynapticCircuit
from tools import advance_wang_accuracy_dt as stage
from tools import score_wang_accuracy_dt as scoring
from tools.propose_final_wang_fit import save


def record(identity, *, J, paired=(), eligible=False):
    return dict(schema=stage.search.MEASUREMENT_SCHEMA, scope=scoring.SCOPE, task="3class",
                stage=140, repeat_ids=stage.R3 if paired else stage.R1, reference_J=1.,
                physical_trial_identity=identity, selected=dict(
                    J=J, threshold_hz=25., score=dict(eligible_for_promotion=eligible,
                    passes_scientific_gates=False), per_repeat_J_delta=list(paired),
                    paired_improvement_repeats=sum(delta < 0. for delta in paired)))


def test_pilot_design_freezes_inactive_fields():
    center = SynapticCircuit().to_dict()
    proposals = stage.pilot_circuits(center)
    assert proposals == stage.pilot_circuits(center)
    assert len({tuple(sorted(row.items())) for row in proposals}) == 4
    for key, (lo, hi) in stage.INITIAL.items():
        assert lo < min(row[key] for row in proposals) < center[key] < max(row[key] for row in proposals) < hi
    assert all(row["gaba_decay_ms"] == center["gaba_decay_ms"] for row in proposals)


@pytest.mark.parametrize("first,followup,execution", [(100, True, 140), (100, False, 100),
                                                    (40, True, 40), (140, False, 140)])
def test_new_proposal_execution_combines_only_mandatory_full_followup(first, followup, execution):
    policy = stage.proposal_execution(dict(first_stage=first, full_followup_for_control_eligible_R1=followup))
    assert policy["objective_fidelity"] == first
    assert policy["execution_fidelity"] == execution
    assert (policy["execution_reason"] == "control_eligible_R1_already_requires_full_TRAIN") == (
        first == 100 and followup)


def test_combined_full_execution_waits_for_actual_full_cost_and_r3(tmp_path):
    registration, plan_pin = dict(sha256="1" * 64), dict(sha256="2" * 64)
    base = dict(plan_sha256=plan_pin["sha256"], geometry=dict(geometry_sha256="3" * 64),
                native_protocol=make_protocol())
    plan = dict(phase_manifest_sha256="4" * 64)
    params = stage.pilot_circuits(SynapticCircuit().to_dict())[0]
    identity = stage.native_key(params, base, plan)
    policy = stage.proposal_execution(dict(first_stage=100, full_followup_for_control_eligible_R1=True))
    proposal = save(tmp_path / "proposal.json", dict(schema=stage.SCHEMA, task="3class",
        registration=registration, plan=plan_pin, action="measure_BoTorch_proposals",
        proposal=dict(actual_costs_only=True, full_followup_for_control_eligible_R1=True, **policy),
        dispatch=dict(phase=stage.TRAIN_PHASES[policy["execution_fidelity"]],
                      trials=[stage.trial("probe", params, stage.R1)])))

    def progress(rows, pending=()):
        return stage.round_progress([proposal["path"]], registration, "3class", base, plan, rows, pending, None)

    prefix = record(identity, J=1.2) | dict(stage=100, threshold_results=[dict(native_controls_eligible=True)])
    assert not progress([prefix])["rounds"][0]["complete"]
    full = record(identity, J=.8, eligible=True)
    assert not progress([prefix, full])["rounds"][0]["complete"]
    jitter = record(identity, J=.98, paired=(-.08, -.02, .03), eligible=True)
    assert not progress([prefix, full, jitter], pending=[identity])["rounds"][0]["complete"]
    closed = progress([prefix, full, jitter])
    assert closed["rounds"][0]["complete"]
    assert closed["consecutive_complete_rounds_without_gain"] == 1
    assert closed["best_repeatable"] is None
    gain = record(identity, J=.8, paired=(-.21, -.19, -.20), eligible=True)
    assert progress([prefix, full, gain])["consecutive_complete_rounds_without_gain"] == 0


def test_unqualified_100_screen_preserves_control_eligible_full_followup(tmp_path):
    registration, plan_pin = dict(sha256="1" * 64), dict(sha256="2" * 64)
    base = dict(plan_sha256=plan_pin["sha256"], geometry=dict(geometry_sha256="3" * 64),
                native_protocol=make_protocol())
    plan = dict(phase_manifest_sha256="4" * 64)
    params = stage.pilot_circuits(SynapticCircuit().to_dict())[0]
    identity = stage.native_key(params, base, plan)
    full = record(identity, J=1.2, eligible=False) | dict(actual_native_objective=True)
    scope = stage.pilot_screen([full])
    assert scope["first_stage"] == 100 and scope["full_followup_for_control_eligible_R1"]
    # The prefix lacks a DT cell even though the circuit controls passed.
    small = full | dict(stage=100, actual_native_objective=False, selected=None,
                         threshold_results=[dict(native_controls_eligible=True)])
    assert stage.stage_transition(small, full_followup=True) == "extend_same_repeat_to_140"
    assert stage.stage_transition(small | dict(threshold_results=[dict(native_controls_eligible=False)]),
                                  full_followup=True) == "ineligible_native_or_DT"
    pin = save(tmp_path / "proposal.json", dict(schema=stage.SCHEMA, task="3class",
        registration=registration, plan=plan_pin, action="measure_BoTorch_proposals",
        proposal=dict(actual_costs_only=True, full_followup_for_control_eligible_R1=True),
        dispatch=dict(phase="train100", trials=[stage.trial("probe", params, stage.R1)])))
    args = [pin["path"]], registration, "3class", base, plan
    assert not stage.round_progress(*args, [small], (), None)["rounds"][0]["complete"]
    assert stage.round_progress(*args, [small, full], (), None)["rounds"][0]["complete"]


def test_kaggle_rounds_count_only_after_the_exact_science_paths_finish(tmp_path):
    registration, plan_pin = dict(sha256="1" * 64), dict(sha256="2" * 64)
    base = dict(plan_sha256=plan_pin["sha256"], geometry=dict(geometry_sha256="3" * 64),
                native_protocol=make_protocol())
    plan = dict(phase_manifest_sha256="4" * 64)
    center = SynapticCircuit().to_dict()
    params = stage.pilot_circuits(center)
    identities = [stage.native_key(parameter, base, plan) for parameter in params]
    pilot_history = []
    for n in range(3):
        pin = save(tmp_path / f"previous-{n}.json", dict(
            schema=stage.SCHEMA, task="3class", registration=registration, plan=plan_pin,
            action="measure_BoTorch_proposals", proposal=dict(actual_costs_only=True),
            dispatch=dict(phase="train_full", trials=[stage.trial(f"probe-{n}", params[n], stage.R1)])))
        pilot_history.append(pin["path"])

    args = registration, "3class", base, plan
    r1_a, r1_b = (record(identity, J=1.1) for identity in identities[:2])
    r1_c = record(identities[2], J=.8, eligible=True)
    def progress(rows, *, pending=(), previous=pilot_history):
        return stage.round_progress(previous, *args, rows, pending, None)

    unfinished = progress([r1_a, r1_b, r1_c], pending=[identities[1]])
    assert unfinished["consecutive_complete_rounds_without_gain"] == 1
    assert [r["complete"] for r in unfinished["rounds"]] == [True, False, False]
    plateau = progress([r1_a, r1_b, r1_c])
    assert plateau["consecutive_complete_rounds_without_gain"] == 2
    assert plateau["best_measured_is_scientific_acceptance"] is False
    assert plateau["best_measured"]["physical_trial_identity"] == identities[2]

    jitter = record(identities[2], J=.98, paired=(-.08, -.02, .03), eligible=True)
    assert stage.confirmed_gain(jitter) is None
    gain = record(identities[2], J=.8, paired=(-.21, -.19, -.20), eligible=True)
    advanced = progress([r1_a, r1_b, r1_c, gain])
    assert advanced["consecutive_complete_rounds_without_gain"] == 0
    assert advanced["best_repeatable"]["gain_vs_reference"] == pytest.approx(.2)
    assert advanced["best_repeatable"]["physical_identity"] == identities[2]
