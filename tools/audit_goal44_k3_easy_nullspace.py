"""Test a fixed nuisance direction after protecting easy K3 dose margins."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal44_k3_nuisance_projection as prior

import numpy as np
from scipy.linalg import svd

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal44_K3_grouped_easy_margin_nullspace_v1"
PREVIOUS = prior.OUT / "k3_nuisance_projection_02.json"
PREVIOUS_SHA = "3132749e85ba7eac85d163b8217a41543e7fbfe02f75d22e481f5a9c8af4811a"
CLOCKS = (250, 1000)
RANK_RCOND = 1e-10
GROUP_ASSIGN = prior.original.probe.inner_assignment
DESIGN = {
    "scope": "Use all 420 original source_0 ownTRAIN visual rows, exact protected t11 schedules and three original deterministic source groups. All five noises of each source stay together. No behavioral outcome is opened.",
    "seed": "Reuse the one sealed visual-only paired corruption direction and its fixed strength .5. The original human-TRAIN t11 head is the fixed anchor and previously used these source_0 outcomes. This is conditional screening of the correction and no independent evaluation of the anchor.",
    "method": "In complementary sources, form the exact local Jacobian of both true-vs-rival integrated rectified margins at 250 and 1000 ms for previously correct 68% and 74% images. Remove the seed's row-space component using SVD. Retain its remaining magnitude. Use exactly one projected correction per group, no intercept, labels at inference, future input, adjustment or head search.",
    "measure": "Recompute the exact nonlinear rates and strict ranks on the untouched source groups. Preserve every previously correct easy rank and every prior unique decision from new ties/zeros at both clocks in each source group. Require at least one more Cow92 Dog sensory rank pooled at each clock and no focal count loss in any group. A pass qualifies only a separate predeclared behavioral assay.",
}


def plan():
    original = prior.original.fixed(PREVIOUS, PREVIOUS_SHA)
    old = read(checked(original))
    require(old["status"] == "verified_target_free_nuisance_projection"
            and not old["human_outcomes_opened"] and not old["held_outcomes_opened"],
            "Exact visual-only nuisance direction required")
    return dict(schema=SCHEMA, status="locked_before_grouped_projection",
                design=DESIGN, direction=original, inputs=prior.inputs(),
                source_files=[bind(__file__), bind(prior.__file__), bind(GROUP_ASSIGN.__code__.co_filename)],
                clocks_ms=CLOCKS, singular_relative_cutoff=RANK_RCOND,
                human_outcomes_opened=False, held_outcomes_opened=False, new_native_paths=0)


def register(output):
    return save_new(prior.fresh(output), dict(**plan(), recorded_at=now()))


def group_assignment(ref, ids, labels, noise):
    samples = read(checked(ref))["features"]["samples"]
    source = np.array([samples[i]["source_id"] for i in ids])
    assignments = GROUP_ASSIGN([
        dict(source_id=str(s), true_label_vision=int(c)) for s, c in zip(source, labels, strict=True)
    ], "source", 3)
    groups = np.array([assignments[s] for s in source])
    require(set(groups) == {0, 1, 2} and len(assignments) == 84 and
            all(len(set(groups[source == s])) == 1 and
                tuple(sorted(noise[source == s])) == prior.original.probe.LEVELS
                for s in assignments), "Each source's five noises must remain together")
    return groups, source


def jacobian(features, raw, baseline, labels, noise):
    rows = []
    for ms in CLOCKS:
        selected = np.flatnonzero((noise <= .74) & (prior.rank(baseline, ms) == labels))
        width = prior.width(ms)
        d = np.einsum("ntd,ntk,t->nkd", features[selected], raw[selected] > 0, width) / width.sum()
        for pos, index in enumerate(selected):
            desired = labels[index]
            for rival in np.flatnonzero(np.arange(3) != desired):
                row = np.zeros((3, features.shape[-1]))
                row[desired], row[rival] = d[pos, desired], -d[pos, rival]
                rows.append(row.ravel())
    return np.stack(rows)


def projection(jac, seed):
    _, values, right = svd(jac, full_matrices=False)
    rank = int((values > RANK_RCOND * values[0]).sum())
    basis = right[:rank]
    flat = seed.T.ravel()
    delta = flat - basis.T @ (basis @ flat)
    residual = float(np.max(np.abs(jac @ delta)))
    cross = float(np.abs(np.dot(delta, flat - delta)))
    require(0 < rank < flat.size and residual < 1e-10 and cross < 1e-10 and
            np.linalg.norm(delta) <= np.linalg.norm(flat) + 1e-12, "Tangent projection verification failed")
    return delta.reshape(seed.T.shape).T, dict(constraints=len(jac), rank=rank, nullity=flat.size-rank,
        minimum_retained_singular_value=float(values[rank-1]),
        maximum_linear_margin_change=residual, orthogonality_error=cross,
        original_direction_norm=float(np.linalg.norm(flat)), projected_direction_norm=float(np.linalg.norm(delta)))


def apply_grouped(ref, old, ids, labels, noise, features, physical):
    head = np.load(checked(ref["head"]), allow_pickle=False)
    direction = np.array(old["direction"])
    require(prior.original.seal_array(direction) == old["direction_sha256"],
            "Sealed nuisance direction changed")
    seed = prior.corrected_head(head, direction) - head
    np.testing.assert_array_equal(prior.rates(features, head), physical)
    groups, sources = group_assignment(ref["worker"], ids, labels, noise)
    candidate = np.empty_like(physical)
    reports = []
    for group in sorted(set(groups)):
        train, valid = groups != group, groups == group
        require(not set(sources[train]) & set(sources[valid]), "Fold source leakage")
        jac = jacobian(features[train], features[train] @ head, physical[train], labels[train], noise[train])
        delta, proof = projection(jac, seed)
        altered = head + delta
        actual = prior.rates(features[valid], altered)
        np.testing.assert_array_equal(prior.rates(np.zeros((1,30,256)), altered), np.zeros((1,30,3)))
        prefix = features[valid][:2].copy()
        prefix[:,8:] += 1.
        np.testing.assert_array_equal(prior.rates(prefix, altered)[:,:8], actual[:2,:8])
        np.testing.assert_array_equal(prior.rates(features[valid][::-1], altered)[::-1], actual)
        candidate[valid] = actual
        reports.append(dict(group=int(group), fit_sources=len(set(sources[train])),
                            assessment_sources=len(set(sources[valid])), proof=proof,
                            exact_nonlinear_assessment=assessment(physical[valid], actual, labels[valid], noise[valid]),
                            projected_head=prior.original.seal_array(altered)))
    return candidate, reports


def assessment(baseline, candidate, labels, noise):
    result = {}
    focal = (labels == 0) & (noise == .92)
    for ms in CLOCKS:
        before, after = (prior.rank(arm, ms) for arm in (baseline, candidate))
        easy = (noise <= .74) & (before == labels)
        result[str(ms)] = dict(focal_images=int(focal.sum()), old_dog=int(((before == 1) & focal).sum()),
                              new_dog=int(((after == 1) & focal).sum()), easy_protected=int(easy.sum()),
                              easy_rank_changed=int((easy & (after != before)).sum()),
                              new_rejects=int(((before >= 0) & (after < 0)).sum()))
    return result


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = prior.fresh(output)
    registration = prior.original.fixed(registration, digest)
    lock = read(checked(registration))
    expected = plan()
    expected["clocks_ms"] = list(CLOCKS)
    require({k:v for k,v in lock.items() if k != "recorded_at"} == expected,
            "Source, design or prior result differs")
    try:
        with prior.original.reserve(prior.original.WORK/"cpu_fit_slots",timeout=60), prior.original.threadpool_limits(limits=1):
            ids,labels,noise,features,physical = prior.presented_inputs(lock["inputs"])
            old = read(checked(lock["direction"]))
            candidate, groups = apply_grouped(lock["inputs"],old,ids,labels,noise,features,physical)
            pooled = assessment(physical,candidate,labels,noise)
            all_fold = [row for g in groups for row in g["exact_nonlinear_assessment"].values()]
            guards = dict(
                pooled_both_clocks_focal_gain=all(v["new_dog"] > v["old_dog"] for v in pooled.values()),
                every_group_focal_nonworse=all(v["new_dog"] >= v["old_dog"] for v in all_fold),
                every_group_easy_preserved=all(v["easy_rank_changed"] == 0 for v in all_fold),
                no_new_rejects=all(v["new_rejects"] == 0 for v in all_fold))
        return save_new(output, dict(schema=SCHEMA,status="verified_grouped_target_free_margin_projection",
            registration=registration,pooled=pooled,groups=groups,guards=guards,
            qualifies_separate_ownTRAIN_behavior_screen=all(guards.values()),exact_t11_replay=True,
            human_outcomes_opened=False,held_outcomes_opened=False,new_native_paths=0,model_promoted=False,
            process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA,status="technical_stop_preserved",registration=registration,
            error_type=type(error).__name__,error=str(error),human_outcomes_opened=False,held_outcomes_opened=False,
            new_native_paths=0,process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    reg, act = sub.add_parser("register"),sub.add_parser("run")
    for action in (reg,act):
        action.add_argument("--output",type=Path,required=True)
    act.add_argument("--registration",type=Path,required=True)
    act.add_argument("--digest",required=True)
    arguments = vars(parser.parse_args())
    if arguments.pop("action") == "register":
        print(register(**arguments))
    else:
        print(run(**arguments))

