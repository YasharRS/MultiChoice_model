"""Bound leader-only redistribution on archived K3 t11 TRAIN native support."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import warnings

from tools import audit_goal40_k3_early_directional_conflict as conflict
from tools import audit_goal40_k3_jsd_components as decomposition

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.special import rel_entr
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


probe, neutral, scope = conflict.probe, conflict.neutral, conflict.scope
OUT = probe.WORK / "pooled_human_fit_20261112_v41"
PRIOR = scope.OUT / "k3_early_directional_conflict_03.json"
PRIOR_SHA = "bbba1cee3485809bc56aec9a5413e78fc6c1754346220fe382049827657a016f"
SCHEMA = "goal41_K3_t11_leader_mass_capacity_v1"
SOURCES = (Path(__file__), *conflict.SOURCES, *decomposition.SOURCE_FILES)
TOL = 1e-9
MAX_CUTS = 16


def fresh(output):
    require(output.resolve().is_relative_to(OUT.resolve()) and output.parent.is_dir() and not output.exists(),
            "Fresh Goal41 output path required")


def register(output):
    fresh(output)
    start = process_time()
    prior = bind(PRIOR)
    require(prior["sha256"] == PRIOR_SHA, "Exact verified R3 source/prefix proof required")
    report = read(checked(prior))
    old_lock = read(checked(report["registration"]))
    require(report["covered_native_paths"] == 450 and report["covered_images"] == 150
            and report["human_rows"] == 3000 and not report["held_outcomes_read"]
            and report["prefix"] == old_lock["prefix"] == conflict.physical_prefix(conflict.timing.RULE)
            and old_lock["sources"] == [bind(p) for p in conflict.SOURCES], "Original predecision scope changed")
    neutral_lock = read(checked(old_lock["inputs"]["prior_registration"]))
    margins = neutral_lock["original_margins"]
    return save_new(output, dict(schema=SCHEMA, status="sealed_before_capacity_scoring", inputs=dict(
        paired_replay=prior, paired_replay_registration=report["registration"]), sources=[bind(p) for p in SOURCES],
        original_TRAIN_signature=scope.protected.SIGNATURE, original_margins=margins,
        task="3class", context="protected t11 source_0 TRAIN neutral center", images=150, sources_count=30,
        native_paths=450, human_rows=3000, prefix=old_lock["prefix"],
        design="Choose the unique leader of the duration-weighted early sensory rates using the seven original "
               "complete bins before the t11 dwell gate. Allow an oracle to release any fraction from zero to "
               "all of the observed R3 probability mass of that early leader per image. Redistribute only to "
               "already observed nonleader choice options, exactly in their original relative proportions. "
               "Retain ties and timeouts; no new or unsupported rival probability, no change on ties in the sensory "
               "leader or a one-choice empirical support. This is an intentionally generous observational bound, "
               "not a deployable readout, fit, or claim about unobserved physical choices.",
        estimands="Original base-2 choice JSD and absolute accuracy error over 15 class/noise cells, original "
                  "max pooled response bias, mean accuracy error at 68/74%, original tie/timeout shares and focal "
                  "Cow92 dog share (move positively toward its human value). Equal images within cells.",
        absolute="Original human-human JSD and accuracy margins must both pass on one witness, with focal "
                 "recovery and all reference bias/easy/omission guards. No change to original acceptance.",
        partial="Separately quantify a common proportional improvement of JSD, accuracy error and remaining Cow92 "
                "dog gap versus the exact archived R3 center, at unchanged bias/easy/omission guards. This is a "
                "diagnostic of partial headroom only. Numerical resolution 1e-9 is not a behavioral criterion.",
        solver="First check the linear focal capacity analytically. Then small HiGHS LPs for accuracy and "
               "JSD supporting-line relaxations, using original support and reporting exact objective/guard replay. "
               "Distinguish feasibility witnesses, exclusion bounds and unresolved numerics.",
        max_JSD_cut_rounds=MAX_CUTS, held_outcomes_allowed=False, targets_opened=False,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def release_vectors(native, early_hz):
    unique = np.sum(early_hz == early_hz.max(1, keepdims=True), axis=1) == 1
    lead = early_hz.argmax(1)
    onehot = np.eye(5)[lead]
    q = native / 3.
    rivals = q * (1.-onehot)
    rivals[:, 3:] = 0.
    total = rivals.sum(1, keepdims=True)
    leader_mass = np.sum(q*onehot, axis=1, keepdims=True)
    active = unique & (total[:,0] > 0.) & (leader_mass[:,0] > 0.)
    conditional = np.divide(rivals, total, out=np.zeros_like(rivals), where=total > 0.)
    delta = np.where(active[:,None], leader_mass*(conditional-onehot), 0.)
    np.testing.assert_allclose(delta.sum(1), 0., atol=1e-12, rtol=0.)
    require(np.all(delta[q == 0.] == 0.) and np.all(delta[:,3:] == 0.)
            and np.all(q+delta >= -1e-12), "Release changed empirical support or omissions")
    return q, delta, active, unique


def aggregate(q, delta, active, target, labels, noise):
    groups = [(value, label) for value in probe.LEVELS for label in range(3)]
    cell = np.array([groups.index((float(level), int(label))) for level, label in zip(noise, labels, strict=True)])
    counts = np.bincount(cell)
    np.testing.assert_array_equal(counts, np.full(15, 10))
    selector = np.eye(15)[cell].T / counts[:,None]
    changes = (selector[:,None,:] * delta.T[None,:,:])[:,:,active].reshape(75, int(active.sum()))
    return groups, selector @ q, selector @ target, changes, cell


def terms(p, q):
    middle = .5*(p+q)
    return .5*(rel_entr(p, middle)+rel_entr(q, middle))/np.log(2.)


def metrics(response, human, groups):
    labels = np.array([label for _, label in groups])
    errors = np.abs(response[np.arange(15), labels] - human[np.arange(15), labels])
    return dict(choice_jsd=float(terms(response, human).sum()/15), accuracy_mae=float(errors.mean()),
        max_response_bias=float(np.abs((response-human).mean(0)[:3]).max()), easy_accuracy_mae=float(errors[:6].mean()),
        cow92_dog=float(response[12,1]), tie_fraction=float(response[:,3].mean()), timeout_fraction=float(response[:,4].mean()))


def capacity_solver(reference, human, effect, groups, base, mode, margin):
    """A linear tangent epigraph gives an optimistic outer bound and exact replayable witnesses."""
    n = effect.shape[1]
    width = n + 15 + 75 + 1
    acc = np.eye(width)[n:n+15]
    js = np.eye(width)[n+15:n+90]
    slack = np.eye(width)[-1]
    P = np.pad(effect, ((0,0), (0,width-n))).reshape(15,5,width)
    labels = np.array([label for _, label in groups])
    ii = np.arange(15)
    centered = reference-human
    correctness = centered[ii, labels]
    response = centered.mean(0)[:3]
    focal = P[12,1]
    rows = [*(P[ii,labels]-acc), *(-P[ii,labels]-acc), acc[:6].mean(0),
            *P.mean(0)[:3], *(-P.mean(0)[:3]), focal]
    upper = [*(-correctness), *correctness, base["easy_accuracy_mae"],
             *(base["max_response_bias"]-response), *(base["max_response_bias"]+response), human[12,1]-base["cow92_dog"]]
    constraints = dict(bias=base["max_response_bias"], easy=base["easy_accuracy_mae"])
    if mode == "partial":
        scales = (base["choice_jsd"], base["accuracy_mae"], human[12,1]-base["cow92_dog"])
        require(min(scales) > 0., "Original protected discrepancies must be positive")
        rows += [js.sum(0)/15+scales[0]*slack, acc.mean(0)+scales[1]*slack, -focal+scales[2]*slack]
        upper += [base["choice_jsd"], base["accuracy_mae"], 0.]
        objective, s_bound = -slack, (0.,1.)
    else:
        rows += [-focal]
        upper += [0.]
        s_bound = (0.,0.)
        if mode == "accuracy_floor":
            objective = acc.mean(0)
        else:
            rows += [acc.mean(0)]
            upper += [margin["accuracy"]]
            objective = js.sum(0)/15
    bounds = [(0.,1.)]*n+[(0.,None)]*90+[s_bound]
    target = human.ravel()
    base_vector = reference.ravel()
    best = None
    iterations = []
    position = reference
    started = perf_counter()
    for iteration in range(1 if mode == "accuracy_floor" else MAX_CUTS):
        if mode != "accuracy_floor":
            at = np.maximum(position.ravel(), 1e-8)
            slope = .5*np.log2(2*at/(at+target))
            rows.extend(slope[:,None]*P.reshape(75,width)-js)
            upper.extend(slope*(at-base_vector)-terms(at,target))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=OptimizeWarning)
            result = linprog(objective, A_ub=np.asarray(rows), b_ub=np.asarray(upper), bounds=bounds, method="highs",
                             options=dict(threads=1, primal_feasibility_tolerance=TOL, dual_feasibility_tolerance=TOL))
        if not result.success:
            return dict(status="solver_failure_or_infeasible", solver_status=int(result.status), message=result.message,
                        iterations=iterations, witness=best, constraints=constraints)
        position = reference + (effect @ result.x[:n]).reshape(15,5)
        require((position >= -TOL).all(), "LP escaped physical choice simplex")
        position = np.maximum(position, 0.)
        value = metrics(position, human, groups)
        require(max(abs(value["tie_fraction"]-base["tie_fraction"]),
                    abs(value["timeout_fraction"]-base["timeout_fraction"])) <= TOL,
                "A solver output altered omissions")
        valid = (value["max_response_bias"] <= base["max_response_bias"]+TOL
                 and value["easy_accuracy_mae"] <= base["easy_accuracy_mae"]+TOL
                 and base["cow92_dog"]-TOL <= value["cow92_dog"] <= human[12,1]+TOL)
        require(valid, "LP replay violated a registered unchanged guard")
        if mode == "partial":
            actual = min((base["choice_jsd"]-value["choice_jsd"])/scales[0],
                         (base["accuracy_mae"]-value["accuracy_mae"])/scales[1],
                         (value["cow92_dog"]-base["cow92_dog"])/scales[2])
            bound = -float(result.fun)
            improves = best is None or actual > best["objective"]
            require(actual <= bound+TOL, "Exact witness exceeded its optimistic partial bound")
        else:
            actual = value["accuracy_mae" if mode == "accuracy_floor" else "choice_jsd"]
            bound = float(result.fun)
            improves = best is None or actual < best["objective"]
            require(actual+TOL >= bound, "Exact witness is below its optimistic lower bound")
        iterations.append(dict(round=iteration+1, outer_bound=bound, exact_objective=float(actual)))
        if improves:
            best = dict(objective=float(actual), metrics=value, release_fractions=result.x[:n].tolist())
        if abs(best["objective"]-bound) <= 1e-7 or perf_counter()-started > 20.:
            break
    return dict(status="completed_with_exact_replay", iterations=iterations, outer_bound=bound, witness=best,
                optimization_wall_seconds=perf_counter()-started, constraints=constraints)


def run(registration, digest, output):
    fresh(output)
    start, wall = process_time(), perf_counter()
    opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA and lock["status"] == "sealed_before_capacity_scoring"
                and lock["sources"] == [bind(p) for p in SOURCES] and not lock["held_outcomes_allowed"],
                "Exact prospective capacity lock required")
        prior = read(checked(lock["inputs"]["paired_replay"]))
        old = read(checked(lock["inputs"]["paired_replay_registration"]))
        refs = old["inputs"]["archive"]
        with reserve(probe.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            ids, sources, labels, noise, _, inner = conflict.select_rows(refs["protocol"], old["inputs"]["worker"], refs["ownTRAIN_membership"])
            require(ids.tolist() == old["image_indices"] and inner.tolist() == old["grouped_folds"], "Original paired groups changed")
            with patch.object(neutral.Inventory, "__init__", conflict.inventory_repair.inventory_init), \
                    patch.object(neutral, "read_proof", conflict.schema_repair.compatible_read):
                sample, decisions, proof = neutral.physical(refs)
            require(len(decisions) == 450 and set(sample) == set(ids), "Paired native scope differs")
            for index, source, label, level in zip(ids, sources, labels, noise, strict=True):
                row = sample[index]
                require((row["source_id"], row["label"], row["noise_level"]) == (source, label, level), "R3 stimulus mismatch")
            with np.load(checked(refs["frozen_inputs"]), allow_pickle=False) as frozen:
                positions = {index:i for i,index in enumerate(frozen["index"])}
                selected = [positions[index] for index in ids]
                n = lock["prefix"]["complete_bins"]
                lengths = frozen["bin_lengths_seconds"][:n]
                early = np.average(frozen["physical_additional_rates_Hz"][selected,:n], axis=1, weights=lengths)
            np.testing.assert_array_equal(np.rint(lengths/.0001).astype(int), np.diff(lock["prefix"]["boundary_ticks"]))
            native = np.eye(5)[[[decisions[r,index] for r in range(3)] for index in ids]].sum(1)
            q, delta, active, unique = release_vectors(native, early)
            opened = True
            with np.load(checked(refs["targets"]), allow_pickle=False) as targets:
                full = targets["full"]
            allowed = np.flatnonzero(full.sum(1))
            require(full.shape == (540,3) and len(allowed) == 420 and set(ids) <= set(allowed), "OwnTRAIN targets differ")
            exact = 20.*full[ids]/full[ids].sum(1,keepdims=True)
            np.testing.assert_allclose(exact, np.rint(exact), atol=1e-10, rtol=0.)
            human = np.pad(np.rint(exact)/20., ((0,0),(0,2)))
            groups, ref, target, effect, cell = aggregate(q, delta, active, human, labels, noise)
            base = metrics(ref, target, groups)
            prior_r3 = read(checked(old["inputs"]["prior"]))["results"]["all_150"]["pooled_R3"]
            np.testing.assert_allclose([base[k] for k in ("choice_jsd","accuracy_mae","max_response_bias")],
                                       [prior_r3[k] for k in ("choice_jsd","accuracy_mae","max_response_bias")], atol=1e-12, rtol=0.)
            focal = cell == 12
            focal_max = float(base["cow92_dog"] + np.maximum(effect[12*5+1],0.).sum())
            result = dict(cow92_dog_unconstrained_leader_release_max=focal_max, human_cow92_dog=float(target[12,1]),
                cow92_images_with_dog_support=int((native[focal,1]>0.).sum()),
                cow92_images_with_positive_dog_release=int((delta[focal,1]>0.).sum()),
                cow92_images_with_any_release=int(active[focal].sum()), active_release_images=int(active.sum()),
                nonunique_early_leader_images=int((~unique).sum()))
            if focal_max <= base["cow92_dog"]+TOL:
                result.update(disposition="No focal improvement is possible under the empirical support-preserving release family; joint partial and absolute recovery fail without an optimization.",
                              partial_joint_witness=False, absolute_joint_possible=False, optimizer_invoked=False)
            else:
                margins = lock["original_margins"]
                floor = capacity_solver(ref,target,effect,groups,base,"accuracy_floor",margins)
                partial = capacity_solver(ref,target,effect,groups,base,"partial",margins)
                witness = partial.get("witness")
                partial_pass = bool(witness and witness["objective"] > TOL)
                absolute = None
                if floor.get("outer_bound",0.) > margins["accuracy"]+TOL:
                    absolute_pass = False
                    disposition = "Accuracy floor exceeds original margin even without the absolute JSD requirement."
                else:
                    absolute = capacity_solver(ref,target,effect,groups,base,"absolute_jsd",margins)
                    best = absolute.get("witness")
                    absolute_pass = (False if absolute.get("outer_bound",0.) > margins["choice_jsd"]+TOL else
                        True if best and best["metrics"]["choice_jsd"] <= margins["choice_jsd"]
                        and best["metrics"]["accuracy_mae"] <= margins["accuracy"]
                        and best["metrics"]["cow92_dog"] > base["cow92_dog"]+TOL else None)
                    disposition = "See exact witness and outer bounds; an optimistic partial gain never qualifies a native model."
                result.update(optimizer_invoked=True, partial_joint_witness=partial_pass, absolute_joint_possible=absolute_pass,
                              disposition=disposition, optimistic_accuracy_floor=floor, partial=partial, absolute_jsd=absolute,
                              release_image_indices=ids[active].tolist())
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_empirical_capacity_audit_complete", registration=bind(registration),
            reference=base, results=result, original_margins=lock["original_margins"], physical_replay=proof,
            original_source_fold_sizes=np.bincount(inner).tolist(), images=150, human_rows=3000, archived_native_paths=450,
            held_outcomes_read=False, new_native_paths=0, new_model_fits=0, ownTRAIN_targets_opened=True,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=bind(registration),
            error_type=type(error).__name__, error=str(error), held_outcomes_read=False, new_native_paths=0,
            ownTRAIN_targets_opened=opened, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    reg = stages.add_parser("register")
    reg.add_argument("--output", type=Path, required=True)
    run_args = stages.add_parser("run")
    run_args.add_argument("--registration", type=Path, required=True)
    run_args.add_argument("--sha256", required=True)
    run_args.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.stage == "register" else run(args.registration,args.sha256,args.output))
