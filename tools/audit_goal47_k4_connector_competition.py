"""Localize focal changes in verified W0 paths with reference and candidate clocks."""

from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from tools import prepare_goal47_regional_rates as pre
from tools.compare_goal38_sensory_reporting import save_new
from tools.diagnose_goal47_focal_input import integrate
from tools.kaggle_parallel_vision import now


WORK = pre.WORK
OUT = WORK / "pooled_human_fit_20261113_v48"
PANEL = dict(path=str(pre.OUT / "panel_01.json"), sha256=pre.PANEL_SHA256)
LOCK = dict(path=str(OUT / "k4_isolated_interventions_review_01.json"),
            sha256="96184c07c477d2eac11abf18a458f97fb2ac6e356af6fe97cebf14922e03e622")
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50.,
              gate_fraction=0.)
FOCAL = {2: 3, 3: 2}


def read_rows(ref, indices):
    with pre.checked(ref).open(encoding="utf-8-sig") as stream:
        rows = [row for line in stream if (row := json.loads(line))["index"] in indices]
    pre.require(len(rows) == len(indices) and {r["index"] for r in rows} == indices
                and all(row["repeat"] == 0 for row in rows), "Exact focal screen required")
    return {row["index"]: row for row in rows}


def inventories(bank):
    archive = pre.read(pre.OUT / "rates_4class.json")["original_native"]["inventories"]
    result = {}
    for ref in [*archive, bank["inventory"]]:
        inv = pre.read(pre.checked(ref))
        pre.require(inv["backup_complete"] and not inv["listing_stale"]
                    and inv["session_status"] == "COMPLETE" and inv["version_number"] == 1,
                    "Require a complete exact-v1 backup")
        batches = {row["name"]: row for row in inv["files"] if row["name"].endswith("/activity.npz")}
        result[inv["ref"]] = Path(inv["local_directory"]).resolve(), batches
    return result


@lru_cache(maxsize=12)
def load_batch(path, digest):
    with np.load(pre.checked(dict(path=path, sha256=digest)), allow_pickle=False) as payload:
        counts, ms, evidence, gain = (payload[k] for k in ("pool_counts", "time_ms", "input_evidence", "gain_hz"))
    pre.require(counts.shape == (20, 4, 30000) and counts.dtype.kind in "iu"
                and evidence.shape == (20, 30, 4) and np.asarray(gain).ndim == 0
                and np.allclose(ms, np.arange(30000) * .1, atol=1e-8, rtol=0.), "Native activity geometry changed")
    return counts, ms, evidence * float(gain)


def trace(row, archive, physical):
    p = row["physical_native_path"]
    pre.require(p["version"] == 1 and p["seed"] == row["native_seed"] and p["slot"] == row["slot"]
                and {key: row.get("readout_" + key, row.get(key)) for key in POLICY} == POLICY,
                "Native clock, slot, seed or policy differs")
    folder, files = archive[p["ref"]]
    entry, = (v for name, v in files.items() if name.endswith(f"/batches/batch_{p['batch']:04d}/activity.npz"))
    path = Path(entry["local_path"]).resolve(strict=True)
    pre.require(path.is_relative_to(folder) and entry["currently_published"]
                and entry["backup_status"] in {"downloaded", "verified"}, "Activity backup escaped its inventory")
    counts, clock, input_hz = load_batch(str(path), entry["sha256"])
    slot = p["slot"]
    np.testing.assert_allclose(input_hz[slot], physical, atol=1e-9, rtol=0.)
    rates = causal_rates(counts[slot:slot+1])
    decision = apply_policy(rates, clock, POLICY, window_ms=1000.)
    pre.require(all(decision[k][0] == row[k] for k in ("choice", "tie", "timeout")), "Endpoint differs from raw spikes")
    tick = None
    if row["choice"] >= 0:
        tick = int(round(decision["crossing_time_ms"][0] / .1))
        np.testing.assert_allclose([row["L_s"], row["gap_hz"]],
                                   [(clock[tick]-50.)/1000., decision["confidence_rate_gap_hz"][0]],
                                   atol=1e-9, rtol=0.)
    return rates[0], tick, dict(path=str(path), sha256=entry["sha256"])


def window(rates, hz, rival, stop):
    if stop is None:
        return None
    r = rates[rival, 500:stop+1]
    lead = r > np.max(np.delete(rates[:, 500:stop+1], rival, axis=0), axis=0)
    over = r > POLICY["threshold_hz"]
    edges = np.flatnonzero(np.diff(np.pad((lead & over).astype(np.int8), (1, 1))))
    threshold_indices = np.flatnonzero(over)
    return dict(rival_input_dose=float(integrate(hz, pre.TICKS, stop+1)[rival]),
                total_input_dose=float(integrate(hz, pre.TICKS, stop+1).sum()),
                rival_rate_at_end_hz=float(r[-1]), rival_peak_hz=float(r.max()),
                first_threshold_tick=int(threshold_indices[0])+500 if len(threshold_indices) else None,
                strict_leading_dwell=bool(np.any(edges[1::2]-edges[::2] >= 501)))


def audit(bank_ref):
    bank = pre.read(pre.checked(bank_ref))
    prep = pre.read(pre.checked(bank["preparation"]))
    panel = pre.read(pre.checked(PANEL))["tasks"]["4class"]
    pre.require(bank["status"] == "verified" and bank["panel"] == PANEL
                and bank["native_data_paths"] == 120 and bank["native_repetitions_per_image"] == 1
                and bank["task"] == "4class" and bank["phase"] == "screen" and bank["variant"] == "w0"
                and not bank["changed_Wang_parameters"] and not prep.get("binned_delivery"),
                "Require verified fixed-W0 Poisson input pilot")
    fixture = pre.read(pre.checked(panel["fixture"]))["rows"]
    indices = {r["index"] for r in fixture if r["index"] in panel["screen_indices"]
               and r["label"] in FOCAL and r["noise_level"] == .92}
    pre.require(len(indices) == 12, "Focal screen coverage differs")
    arms = {arm: read_rows(bank[f"{arm}_endpoint"], indices) for arm in ("reference", "candidate")}
    archive = inventories(bank)
    proofs, results = {}, []
    with np.load(pre.checked(prep["portable_rates"]), allow_pickle=False) as p:
        pre.require(np.array_equal(p["tick_edges"], pre.TICKS), "Wrong physical clock")
        schedule = {int(i): (a,b) for i,a,b in zip(p["index"],p["reference_hz"],p["direct_hz"],strict=True)}
    pre.require(schedule.keys() == set(panel["screen_indices"]), "Wrong physical schedule coverage")
    for i in sorted(indices):
        a, b = (rows[i] for rows in arms.values())
        pre.require((a["source_id"], a["noise_level"], a["label"], a["slot"], a["native_seed"])
                    == (b["source_id"], b["noise_level"], b["label"], b["slot"], b["native_seed"])
                    and b["paired_baseline_native_path"] == a["physical_native_path"],
                    "Paired stimulus, seed or slot differs")
        rival = FOCAL[a["label"]]
        trace_a, trace_b = (trace(row, archive, hz) for row,hz in zip((a,b),schedule[i],strict=True))
        comparison = {}
        for (arm, row), (rates, tick, receipt), hz in zip((("reference", a), ("candidate", b)),
                                                        (trace_a, trace_b), schedule[i], strict=True):
            proofs[receipt["path"]] = receipt
            comparison[arm] = dict(choice=row["choice"], tie=row["tie"], timeout=row["timeout"], decision_tick=tick,
                first_250_ms=window(rates, hz, rival, 2999), through_reference_choice=window(rates, hz, rival, trace_a[1]),
                through_own_choice=window(rates, hz, rival, tick))
        results.append(dict(index=i, target=a["label"], rival=rival, arms=comparison))
    return dict(status="verified_paired_raw_activity", bank=bank_ref, panel=PANEL, source=pre.bind(__file__),
                physical_rates=prep["portable_rates"], exact_activity_files=list(proofs.values()),
                results=results, new_native_paths=0, human_outcomes_read=False, held_outcomes_read=False,
                scope="Fixed 250 ms and paired reference commitment clocks diagnose drive and recruitment. "
                      "Candidate activity at the reference clock can follow candidate commitment; own commitment is also reported. "
                      "No change in eligibility or model selection.", recorded_at=now())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("control", "candidate"))
    args = parser.parse_args()
    if args.run == "control":
        bank = pre.read(pre.checked(LOCK))["comparison_by_job"]["wang-jc3-4c-w0"]["bank"]
    else:
        from tools import review_goal47_k4_connector_pilot as scoring

        choice_review = pre.read(OUT / "k4_choice_distribution_score_01.json")
        pre.checked(choice_review["execution"])
        execution = Path(choice_review["execution"]["path"]).resolve(strict=True)
        row, _ = scoring.verify_deployment(execution)
        controller = pre.read(row["controller"])
        pre.require(controller["stage"] in {"scored", "requires_review"} and controller["exact_status"] == "COMPLETE"
                    and pre.read(pre.checked(controller["bank"]))["preparation"] == row["preparation"]
                    and choice_review["review"]["bank"] == controller["bank"],
                    "Await the verified exact-v1 candidate bank")
        bank = controller["bank"]
    print(save_new(OUT / f"k4_connector_competition_{args.run}_01.json", audit(bank)))


if __name__ == "__main__":
    main()
