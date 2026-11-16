from tools.propose_joint_conv3_wang_wave import METRICS, pareto_front, propose_family


def measured(name, gains, *, variant="competition", fraction=.7, connector="a", failures=()):
    return dict(task="4class", job=name, state="measured_joint_objectives",
                variant=variant, direct_fraction=fraction, direct_gain=1.,
                connector={"path": connector + ".json", "sha256": connector},
                score=name, preparation=name + "-prep", delivery="weighted_Conv3_rate_Poisson",
                normalized_gains=dict(zip(METRICS, gains, strict=True)),
                minimum_normalized_gain=min(gains),
                objectives={key: 1. - value for key, value in zip(METRICS, gains, strict=True)},
                measured_guard_failures=list(failures), observer_identity="shared",
                reference_response_identity="shared", shared_baseline="shared", normalization="shared",
                all_five_and_guards=min(gains) > 0. and not failures)


def test_pending_or_technical_results_do_not_invite_substituted_scores():
    assert propose_family([{"state": "pending"}], 3)["status"] == "waiting_for_compatible_results"
    failed = {"state": "remote_failed_preserved"}
    assert propose_family([failed], 3)["status"] == "no_complete_five_endpoint_candidate"


def test_maximin_nomination_requires_all_metrics_and_guards():
    good = measured("promote", [.4, .5, .2, .3, .1])
    high_but_worse_confidence = measured("tradeoff", [.9, .8, .7, .6, -.1], variant="drive")
    high_but_infeasible = measured("infeasible", [.95] * 5, variant="kinetics", failures=["easy_accuracy_error"])
    result = propose_family([high_but_worse_confidence, good, high_but_infeasible], 3)
    assert result["confirmation"]["score"] == "promote"
    assert result["confirmation"]["actual_repeats_required"] == 3
    assert result["status"] == "candidate_nominated_for_confirmation"
    assert result["proposals"] == []


def test_pareto_tradeoff_proposes_only_unmeasured_single_coordinate_changes():
    one = measured("best-worst", [.5, .2, .3, -.1, .5], fraction=.7)
    two = measured("known", [.3, .2, .4, .1, -.3], fraction=.5)
    dominated = measured("dominated", [.1, .1, .2, -.4, .1], variant="kinetics", fraction=.2)
    assert {row["job"] for row in pareto_front([one, two, dominated])} == {"best-worst", "known"}
    result = propose_family([one, two, dominated], 3)
    assert result["anchor"] == "best-worst"
    assert result["confirmation"] is None
    assert result["proposals"][0]["direct_fraction"] == .9
    assert all(row["measured_objectives"] is None for row in result["proposals"])


def test_bridge_comparison_separates_checkpoint_from_circuit_coordinates():
    regional = measured("regional", [.5, .2, .3, -.1, .5], fraction=.7)
    pooled = measured("pooled", [.3, .2, .4, .1, -.3], fraction=.5, connector="b")
    result = propose_family([regional, pooled], 3)
    match = result["proposals"][0]
    assert match["connector"] == pooled["connector"]
    assert match["variant"] == regional["variant"]
    assert match["direct_fraction"] == regional["direct_fraction"]
    assert match["direct_gain"] == regional["direct_gain"]

