"""Measure t11 rival recruitment on existing paired recurrence ON/OFF trajectories."""

from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from tools import prepare_goal47_regional_rates as pre
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


OUT = pre.WORK / "pooled_human_fit_20261113_v48"
LEDGER = pre.ROOT / "research/GOAL43_EXECUTION_20261112.json"
DEST = OUT / "k3_t11_recurrence_common_clock_01.json"
HEAD = "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=.25)
GATE = 3000
DOG = 1


def has_dwell(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return bool(np.any(boundaries[1::2] - boundaries[::2] >= 501))


def at_clock(record, slot, stop):
    rate = record[slot, :, GATE:stop+1]
    dog = rate[DOG]
    leader = dog > np.maximum(rate[0], rate[2])
    above_threshold = dog > POLICY["threshold_hz"]
    return dict(
        rates_at_ON_decision=rate[:, -1].tolist(), dog_peak_hz=float(dog.max()),
        dog_threshold_dwell=has_dwell(above_threshold),
        dog_leader_dwell=has_dwell(above_threshold & leader))


def summarize(rows):
    defined = [r for r in rows if r["through_ON_decision"] is not None]
    ret = dict(images=len(rows), ON_unique_decisions=len(defined),
               early_dog_input_unique_leaders=sum(r["early_dog_input_unique_leader"] for r in rows))
    for arm in ("ON", "OFF"):
        data = [r["through_ON_decision"][arm] for r in defined]
        ret[arm] = dict(
            dog_responses=sum(r[arm]["choice"] == DOG for r in rows),
            timeouts=sum(r[arm]["timeout"] for r in rows),
            ties=sum(r[arm]["tie"] for r in rows),
            dog_threshold_dwell=sum(r["dog_threshold_dwell"] for r in data),
            dog_leader_dwell=sum(r["dog_leader_dwell"] for r in data),
            median_dog_rate_at_ON_decision_hz=float(np.median([r["rates_at_ON_decision"][DOG] for r in data])))
    return ret


def main():
    wall, cpu = perf_counter(), process_time()
    ledger_ref = pre.bind(LEDGER)
    links = pre.read(pre.checked(ledger_ref))["recurrence_attribution"]["K3_paired_result"]
    bank_ref = links["exact_native_bank"]
    bank = pre.read(pre.checked(bank_ref))
    parity = pre.read(pre.checked(links["archived_ON_parity"]))
    previous = pre.read(pre.checked(links["scope_review"]))
    pre.require(bank["status"] == "verified_exact_paired_t11_bank" and bank["paths"] == 420
                and parity["status"] == "verified_pre_target_exact_ON_parity" and parity["native"] == bank_ref
                and bank["native_nominal_gates_passed"] and not bank["human_targets_opened"]
                and not previous["held_outcomes_opened"], "Use the verified physical recurrence intervention")
    panel_ref = dict(path=str(pre.OUT / "panel_01.json"), sha256=pre.PANEL_SHA256)
    panel = pre.read(pre.checked(panel_ref))
    protocol = pre.read(pre.checked(panel["protocol"]))
    part = panel["tasks"]["3class"]
    fold = protocol["tasks"]["3class"]["folds"]["source"][0]
    indices = set(part["screen_indices"])
    pre.require(part["train_signature"] == fold["train_signature"]
                and {row["source_id"] for row in bank["rows"]} == set(fold["train_ids"])
                and len({row["index"] for row in bank["rows"]}) == bank["paths"],
                "The original source grouping or trajectory support changed")
    archived_rates = pre.read(pre.checked(pre.bind(pre.OUT / "rates_3class.json")))
    pre.require(archived_rates["panel"] == panel_ref and archived_rates["task"] == "3class"
                and archived_rates["original_native"]["inventories"] == [bank["original_inventory"]],
                "Protected t11 rate report differs")
    endpoint_ref = archived_rates["original_native"]["endpoints"]
    by_batch = defaultdict(list)
    for row in bank["rows"]:
        by_batch[str(row["original_batch"])].append(row)
    pre.require(by_batch.keys() == bank["batches"].keys(), "Incomplete physical batch coverage")
    wanted = {r["index"] for r in bank["rows"]}
    with pre.checked(endpoint_ref).open(encoding="utf-8-sig") as stream:
        endpoints = {r["index"]: r for line in stream if (r := json.loads(line))["index"] in wanted}
    pre.require(endpoints.keys() == wanted, "The protected native endpoints are incomplete")
    early = np.clip(GATE - pre.TICKS[:-1], 0, np.diff(pre.TICKS)) / (GATE-pre.TICKS[0])
    data = []
    for batch, rows in by_batch.items():
        record = bank["batches"][batch]
        switches = record["physical"]["args"]["recurrent"]
        pre.require(switches == dict(recurrent_ampa=0., fit_nmda_conductance=0., fit_inhibition=0.),
                    "The physical OFF control must remove all recurrence")
        meta = pre.read(pre.checked(record["original"]["metadata"]))
        slots = [r["slot"] for r in rows]
        pre.require(meta["index"] == int(batch) and meta["model_sha256"] == HEAD
                    and meta["decision_readout_policy"] == POLICY and meta["native_seed"] == 2026110201
                    and sorted(slots) == sorted(record["ownTRAIN_slots"]), "Wrong t11 archive identity")
        paths = [record["original"]["activity"], record["physical"]["raw"]]
        with np.load(pre.checked(paths[0]), allow_pickle=False) as on, \
             np.load(pre.checked(paths[1]), allow_pickle=False) as off:
            clock = on["time_ms"]
            np.testing.assert_array_equal(clock, off["time_ms"])
            np.testing.assert_allclose(clock, np.arange(30000)*.1, atol=1e-8, rtol=0.)
            physical = off["physical_hz"][slots]
            np.testing.assert_array_equal(on["input_evidence"][slots]*float(on["gain_hz"]), physical)
            rates = {name: causal_rates(archive["pool_counts"][slots])
                     for name, archive in (("ON", on), ("OFF", off))}
        results = {arm: apply_policy(value, clock, POLICY, window_ms=1000.)
                   for arm, value in rates.items()}
        for i, item in enumerate(rows):
            ident, slot = item["index"], item["slot"]
            original = meta["items"][slot]
            episode = endpoints[ident]
            native = episode["physical_native_path"]
            pre.require(native["version"] == 1 and native["slot"] == slot and native["batch"] == int(batch)
                        and native["seed"] == meta["native_seed"] and original["index"] == ident
                        and episode["index"] == ident and episode["repeat"] == original["repeat"] == 0
                        and all(item[k] == original[k] == episode[k] for k in ("label", "source_id"))
                        and item["noise"] == original["noise_level"] == episode["noise_level"],
                        "The stimulus, noise, repeat or physical slot do not match")
            by_arm = {arm: dict(choice=int(r["choice"][i]), timeout=bool(r["timeout"][i]),
                                tie=bool(r["tie"][i]))
                      for arm, r in results.items()}
            pre.require(all(episode[k] == v for k, v in by_arm["ON"].items()),
                        "The native t11 choice changed during replay")
            stop, matched = None, None
            if by_arm["ON"]["choice"] >= 0:
                t = results["ON"]["crossing_time_ms"][i]
                stop = round(t/.1)
                pre.require(abs(t - clock[stop]) < 1e-8 and abs((t - 50.)/1000. - episode["L_s"]) < 1e-9,
                            "The original t11 decision clock differs")
                matched = {key: at_clock(arm, i, stop) for key, arm in rates.items()}
            sensory = early @ physical[i]
            data.append(dict(index=ident, label=item["label"], noise=item["noise"], early_input_hz=sensory.tolist(),
                early_dog_input_unique_leader=bool(sensory[DOG] > max(sensory[0], sensory[2])),
                ON_decision_tick=stop, through_ON_decision=matched, **by_arm))
    data.sort(key=lambda row: row["index"])
    focus = [r for r in data if r["label"] == 0 and r["noise"] == .92]
    screen = [r for r in focus if r["index"] in indices]
    pre.require(len(data) == 420 and len(focus) == 28 and len(screen) == 6,
                "Original and matched focal image coverage differs")
    print(save_new(DEST, dict(
        schema="goal47_k3_t11_common_clock_recurrence_audit_v1", status="verified_archived_predecision_attribution",
        source=pre.bind(__file__), archived_bank=bank_ref, archived_ON_parity=links["archived_ON_parity"],
        archived_scope_review=links["scope_review"], archived_endpoints=endpoint_ref, panel=panel_ref,
        policy=POLICY, full_source0_TRAIN=summarize(data), cow92_ownTRAIN=summarize(focus),
        cow92_Goal47_screen=summarize(screen), per_image=data,
        scope="Show the same anchored gated rule on matched ON and no-recurrence spikes as a mechanism diagnostic. "
              "OFF removes fast and slow recurrent excitation and inhibition together. OFF's previously demonstrated "
              "20 Hz nominal-control failure is retained. Matched-time statistics use the actual ON decision clock. "
              "This is one archived paired stream per image, and it does not select a new policy or fit.",
        human_outcomes_read=False, held_outcomes_read=False, new_native_paths=0,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())))


if __name__ == "__main__":
    main()
