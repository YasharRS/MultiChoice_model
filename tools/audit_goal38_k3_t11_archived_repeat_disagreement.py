"""Reconcile t11 archived neutral paths and compare paired choice disagreement."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

from tools import screen_goal38_k3_early_strength_information as early

import numpy as np


previous = early.previous
bound = previous.bound
OUT = bound.OUTPUT
NATIVE = bound.WORK/"kaggle_parallel_vision"
GOAL35 = NATIVE/"goal35-class-column-20261105t113200z"
ARCHIVED = GOAL35/"verified_native_20261106_01"
T11 = NATIVE/"goal33-Ax-native-20261104t233000z"
SCHEMA = "goal38_K3_t11_archived_repeat_disagreement_registration_v1"
CENTER = "a66f3ce1ed92144ac4ede586436ae3b97194142b1d20be194eb1e3b8dcb0dfe6"
CHECKPOINT = "616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966"
SEED = 2026110201
CLASSES = ("cow", "dog", "horse", "tie", "timeout")
LEVELS = (.68, .74, .80, .86, .92)
GRAPH = ("decision/config.py", "decision/inputs.py", "decision/model.py", "decision/synaptic_precision.py",
         "decision/synaptic_precision_graph.py", "decision/standalone_argument_readback.py")
SALT = "goal38-K3-t11-neutral-repeat-sensitivity-v1|"
POLICY = dict(
    scopes="Primary all 150 original balanced Goal35 ownTRAIN images, 10 sources/class and all five noises. Sensitivity 60 nested images, four sources/class selected by the fixed salted SHA256 of source ID with no choice input. Never use original Goal38 mixed-scope oracle selection.",
    physical_gate="Exact Goal33 t11 and neutral Goal35 center parent and checkpoint; equal published graph bytes, runtime config, readout, clock and actual rates across all 450 paths; raw selective counts and readout identity across the original 150 R0 pairs. Require same registered physical seed and archived rotated distinct slot for each new repeat, same image/physical programs, no technical replay counted.",
    independence="Three distinct pre-existing within-image slot substreams, not three independent cohorts. Physical seed and some slots are reused across images. Source leave-one-out is a sensitivity of these archived estimates, not an independent-stream or inferential confidence interval.",
    categories="All three choices plus tie and timeout; retain technical omissions as response states and count as accuracy errors. Human counts are pooled original source_0 aggregate counts with exact 20 per image and zero extra categories.",
    estimands="Within each image D_HH and D_MM are finite-denominator unbiased categorical pair disagreement, 1−sum(n_k(n_k−1))/(R(R−1)). D_HM=1−dot(h/20,m/3). Cross-excess is D_HM−(D_HH+D_MM)/2, half the unbiased squared marginal discrepancy, potentially negative. Equal image and class/noise cell weights. Also report three per-repeat class/noise response shares, JSD and accuracy against original fixed margins; pooled-R3 JSD is descriptive and has finite-repetition plug-in bias.",
    sensitivity="Leave one original source and all its five noisy variants out at a time; recompute per-cell and condition-balanced mean disagreement and margins, report min/max rather than confidence intervals. Cow92 reports each repeat and pooled dog/horse/correct shares. Report whether discrepancy persists in every repeat and whether both D_MM<D_HH and cross-excess>0 survive source deletion. No use of result to change protocol.",
    interpretation="If discrepancy and underdispersion persist across repeats and source sensitivity, more unchanged repeats alone do not become a repair; preserve benchmark and require evidence for another mechanism. If pooling brings separate choice metrics into margins and directional residual disappears, prioritize precise repeat confirmation. Ambiguity at R3 is reported; do not promote or automatically schedule anything. Any final R10 reuse needs approved single final identity and unique stream provenance. Goal35 R0 and Goal33 R0 are one draw, not two.",
)


def ref(path, digest):
    return previous.ref(path, digest)


def read_proof(value):
    return previous.read(previous.checked(value))


def lock(output):
    cpu, wall = time.process_time(), time.perf_counter()
    inputs = dict(
        neutral_bank=ref(ARCHIVED/"comparison.json", "2757e10590d9304dae4a76f6e3f0d06b14549a0ea14d549ed6ad57282716b7bf"),
        neutral_endpoints=ref(ARCHIVED/"center_actual_R3_endpoints.jsonl", "27c8bc282b4d643397087e49013c402337c56917b38bb3f15a73cb244f7cdf4f"),
        goal36_parity=ref(bound.WORK/"coupled_column_wang_20261106/matched_control_parity_20261110_01.json", "75c2406163e2406473eb5f4e30c8baa7906655f2225272320b8e8f46538f574e"),
        original_scope=ref(OUT/"K3_same_time_stochastic_readout_registration_01.json", early.prior.ORIGINAL_LOCK),
        t11_owned_paths=ref(bound.PRIOR_WORK/"K3_t11_readout_bound_01.json", bound.PRIOR_BOUND_SHA),
        t11_lock=ref(bound.PRIOR_WORK/"K3_t11_readout_bound_registration_01.json", bound.PRIOR_REGISTRATION_SHA),
        t11_jobs=bound.archive.bind(bound.ROOT/"dist/kaggle_parallel_vision/goal33-Ax-native-20261104t233000z/jobs_manifest.json"),
    )
    bank, parity, original, raw = [read_proof(inputs[key]) for key in ("neutral_bank", "goal36_parity", "original_scope", "t11_lock")]
    control, = (item for item in parity["controls"] if item["role"] == "K3 neutral center")
    previous.need(control["archived_bank"] == inputs["neutral_bank"] and control["archived_endpoint"] == inputs["neutral_endpoints"]
                  and control["parent_mapping_sha256"] == raw["frozen_head_sha256"] == bound.HEAD
                  and control["archived_mapping_sha256"] == CENTER and control["ordered_evidence_bit_exact"] == 150
                  and bank["status"] == "verified" and raw["ownTRAIN_signature"] == previous.SIGNATURE
                  and original["inputs"]["protocol"] == raw["protocol"] and original["outer_held_allowed"] is False,
                  "Prior archive provenance changed")
    inputs.update(neutral_jobs=bank["jobs_manifest"], ownTRAIN_membership=bank["ownTRAIN_membership"],
                  t11_inventory=raw["exact_job_inventory"], targets=original["inputs"]["targets"],
                  protocol=raw["protocol"], frozen_inputs=raw["frozen_inputs"])
    inputs.update({f"neutral_inventory_{item['repeat']}":item["inventory"] for item in bank["jobs"]})
    for proof in inputs.values():
        previous.checked(proof)
    return bound.publish(output, dict(schema=SCHEMA, status="sealed_before_native_arrays_and_human_targets",
        source=bound.archive.bind(__file__), recorded_at=bound.archive.utc_now(), input_proofs=inputs, policy=POLICY,
        original_margins=original["original_margins"], source_signature=previous.SIGNATURE, salt=SALT,
        source_0_held_allowed=False, pooled_human_arrays_opened=False, native_arrays_opened=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


class Inventory:
    def __init__(self, proof):
        self.info = read_proof(proof)
        self.files = {r["name"]:r for r in self.info["files"] if r["backup_status"] == "verified"}
        self.root = Path(self.info["local_directory"]).resolve()
        self.checked = {}
        weights = self.info["input_weights"]
        checkpoint, = weights["files"]
        cp = dict(path=checkpoint["local_path"], sha256=checkpoint["sha256"])
        previous.need(self.info["backup_complete"] and self.info["version_number"] == 1 and weights["backup_complete"]
                      and checkpoint["backup_status"] == "verified" and cp["sha256"] == CHECKPOINT
                      and previous.checked(cp).stat().st_size == checkpoint["size_bytes"], "Missing frozen checkpoint or inventory")

    def get(self, name):
        if name not in self.checked:
            row = self.files[name]
            path = previous.checked(dict(path=row["local_path"], sha256=row["sha256"]))
            previous.need(path.is_relative_to(self.root) and path.stat().st_size == row["size_bytes"], "Archive artifact differs")
            self.checked[name] = path
        return self.checked[name]

    def batch(self, index):
        folder = f"human_outputs/batches/batch_{index:04d}/"
        meta = previous.read(self.get(folder+"batch.json"))
        with np.load(self.get(folder+"activity.npz"), allow_pickle=False) as z:
            raw = {key:z[key] for key in ("pool_counts", "time_ms", "input_evidence", "gain_hz")}
        with np.load(self.get(folder+"selected_readout.npz"), allow_pickle=False) as z:
            selected = {key:z[key] for key in ("choice", "tie", "timeout", "neural_latency_ms", "confidence_rate_gap_hz")}
        previous.need(raw["pool_counts"].shape == (20,3,30000) and raw["pool_counts"].dtype.kind in "iu"
                      and np.allclose(raw["time_ms"], np.arange(30000)*.1, atol=1.e-8, rtol=0.)
                      and raw["input_evidence"].shape == (20,30,3) and meta["native_seed"] == SEED
                      and meta["decision_readout_policy"] == bound.archive.POLICY, "Original circuit clock/count/readout contract changed")
        return meta, raw, selected


def load_jobs(refs):
    original_job, = (job for job in read_proof(refs["t11_jobs"])["jobs"] if job["job"] == "wang-g33ax-3c-t11")
    jobs = sorted(read_proof(refs["neutral_jobs"])["jobs"], key=lambda job:job["native_plan"]["repeat_shard"])
    bank = read_proof(refs["neutral_bank"])
    control, = (x for x in read_proof(refs["goal36_parity"])["controls"] if x["role"] == "K3 neutral center")
    original_inv = Inventory(refs["t11_inventory"])
    neutral = [Inventory(refs[f"neutral_inventory_{r}"]) for r in range(3)]
    expected_job_settings, configs, environments, common_sources = [], [], [], []
    for i, (job, inv) in enumerate(zip([original_job,*jobs], [original_inv,*neutral], strict=True)):
        report = previous.read(inv.get("human_outputs/report.json"))
        validation = report["gpu_validation"]
        expected_job_settings.append(next(x for x in job["native_plan"]["candidates"] if x["mapping_sha256"] == (CENTER if i else bound.HEAD)))
        previous.need(job["kernel_slug"] == inv.info["ref"] and report["status"] == "complete"
                      and report["job"]["expected_checkpoint_sha256"] == job["expected_checkpoint_sha256"] == {"3class":CHECKPOINT}
                      and validation["passed"] and validation["full_neurons_per_replica"] == 2000
                      and job["decision_readout"] == bound.archive.POLICY and job["native_plan"]["neural_seed"] == SEED,
                      "Exact published runtime, identity, readout or validation changed")
        configs.append(report["config"])
        gp = report["gpu_preflight"]
        environments.append({name:gp[name] for name in ("versions", "nvcc", "host_compiler")})
        code = "wang_code/"+job["bundle_sha256"][:16]+"/"
        common_sources.append({name:bound.archive.bind(inv.get(code+name))["sha256"] for name in GRAPH})
        if i:
            proof = bank["jobs"][i-1]["input_probes"]["goal35_class_column_typed_center_parent_anchor"]["parent_or_center"]
            previous.need(proof["status"] == "verified" and proof["typed_zero_log_gain_center_equals_parent"]
                          and proof["source_ref"] == original_inv.info["ref"] and proof["source_batch"] == 5
                          and proof["checks"]["passed"] and all(proof["checks"]["checks"].values()), "Missing real typed neutral parent replay")
    old_setting, *center_settings = expected_job_settings
    previous.need(all(x == center_settings[0] for x in center_settings)
                  and all(old_setting[key] == center_settings[0][key] for key in ("circuit", "gain", "window_ms"))
                  and old_setting["contrast"] == control["effective_contrast"] == .25 and center_settings[0]["contrast"] == 1.
                  and all(c == configs[0] for c in configs) and all(s == common_sources[0] for s in common_sources)
                  and all(e["versions"] == environments[0]["versions"] for e in environments), "Exact physical runtime or evidence semantics differ")
    return jobs, original_inv, neutral, old_setting, center_settings[0], control["gain_hz"], dict(
        runtime_config=configs[0], installed_versions=environments[0]["versions"], compiler_reports_identical=all(e == environments[0] for e in environments),
        graph_sha256=common_sources[0], checkpoint_sha256=CHECKPOINT, parent_typed_anchor_verified_in_all_three=True)


def raw_choice(raw, selected, slot, row):
    counts = raw["pool_counts"][slot]
    cumul = counts.cumsum(axis=1, dtype=np.int64)
    rolling = cumul.copy()
    rolling[:,500:] -= cumul[:,:-500]
    crossings = bound.archive.first_crossings(rolling, 3000, 500)
    reached = [(t, c) for c, t in enumerate(crossings) if t >= 0]
    tick = min((t for t, _ in reached), default=-1)
    leaders = [c for t, c in reached if t == tick]
    choice = leaders[0] if len(leaders) == 1 else -1
    tie, timeout = len(leaders) > 1, not leaders
    latency = None if tick < 0 else (float(raw["time_ms"][tick])-50.)/1000.
    expected_latency = float(selected["neural_latency_ms"][slot])
    previous.need(choice == row["choice"] == selected["choice"][slot] and tie == row["tie"] == selected["tie"][slot]
                  and timeout == row["timeout"] == selected["timeout"][slot]
                  and (row["L_s"] is None and np.isnan(expected_latency) if latency is None
                       else abs(row["L_s"]-latency) < 1.e-12 and abs(expected_latency/1000.-latency) < 1.e-12),
                  "Exact native endpoint did not replay")
    gap = float(selected["confidence_rate_gap_hz"][slot])
    previous.need((np.isnan(gap) if row["gap_hz"] is None else row["gap_hz"] == gap), "Archived selected gap changed")
    return (3 if tie else 4 if timeout else choice), tick


def physical(refs):
    jobs, t11_inv, neutral_inv, t11_setting, center, gain, proof = load_jobs(refs)
    original = read_proof(refs["t11_owned_paths"])
    lock = read_proof(refs["t11_lock"])
    member = read_proof(refs["ownTRAIN_membership"])
    fold = read_proof(refs["protocol"])["tasks"]["3class"]["folds"]["source"][0]
    owned = {r["index"]:r for r in original["per_path_attainable_ticks"]}
    selection = jobs[0]["native_plan"]["pilot_selection"]
    sample = {r["index"]:r for r in selection["rows"]}
    previous.need(original["registration"] == refs["t11_lock"] and lock["ownTRAIN_signature"] == member["TRAIN_signature"] == fold["train_signature"]
                  and len(owned) == 420 and set(sample) == set(member["pilot_image_indices"]) <= set(owned)
                  and len(sample) == 150 and Counter((r["label"],r["noise_level"]) for r in sample.values()) == Counter({(k,n):10 for k in range(3) for n in LEVELS})
                  and {r["source_id"] for r in sample.values()} <= set(fold["train_ids"])
                  and not {r["source_id"] for r in sample.values()} & set(fold["validation_ids"]), "Original grouped ownTRAIN scope changed")
    with np.load(previous.checked(refs["frozen_inputs"]), allow_pickle=False) as z:
        frozen_hz = dict(zip(z["index"], z["physical_additional_rates_Hz"], strict=True))
    previous.need(len(frozen_hz) == 420, "Frozen program coverage changed")
    grouped = defaultdict(list)
    for index in sample:
        grouped[owned[index]["physical_path"]["batch"]].append(index)
    originals = {}
    for batch, indices in grouped.items():
        meta, raw, readout = t11_inv.batch(batch)
        previous.need(meta["setting"] == t11_setting and float(raw["gain_hz"]) == gain, "Exact original circuit setting changed")
        for index in indices:
            p = owned[index]["physical_path"]
            slot = p["slot"]
            previous.need(p == dict(ref=t11_inv.info["ref"],version=1,batch=batch,slot=slot,seed=SEED)
                          and meta["items"][slot]["index"] == index and np.allclose(raw["input_evidence"][slot]*gain, frozen_hz[index], atol=1.e-13, rtol=1.e-15),
                          "Original t11 archived sensory rates or stream differ")
            originals[index] = (raw["input_evidence"][slot].copy(), raw["pool_counts"][slot].copy(),
                                raw["time_ms"], {k:v[slot] for k,v in readout.items()})
    archived = defaultdict(list)
    with previous.checked(refs["neutral_endpoints"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            archived[row["repeat"],row["batch"]].append(row)
    decisions, paths = {}, set()
    for (repeat, batch), rows in archived.items():
        previous.need(repeat in (0,1,2), "Unexpected neutral repeat")
        inv = neutral_inv[repeat]
        job = jobs[repeat]
        meta, raw, selected = inv.batch(batch)
        planned = job["native_plan"]["batches"][batch]
        previous.need(meta["setting"] == planned["setting"] == center and float(raw["gain_hz"]) == gain
                      and meta["phase"] == planned["phase"] == "goal35_class_column_actual_pilot_image_paths", "Non-data, non-neutral or foreign batch")
        for row in rows:
            index, slot = row["index"], row["slot"]
            item = planned["items"][slot]
            expected = sample[index]
            p = dict(ref=inv.info["ref"], version=1, batch=batch, slot=slot, seed=SEED)
            evidence, original_counts, clock, original_readout = originals[index]
            previous.need((repeat,index) not in decisions and tuple(p.values()) not in paths and row["setting"] == center
                          and row["physical_native_path"] == p and row["native_seed"] == SEED
                          and slot == row["expected_slot"] == (owned[index]["physical_path"]["slot"]+repeat)%20
                          and all(row[k] == item[k] == meta["items"][slot][k] for k in ("index","source_id","label","noise_level","expected_slot","repeat"))
                          and all(row[k] == expected[k] for k in ("source_id","label","noise_level"))
                          and np.array_equal(raw["time_ms"], clock) and np.array_equal(raw["input_evidence"][slot], evidence),
                          "Neutral image mapping, rate program, time or registered stream differs")
            outcome, tick = raw_choice(raw, selected, slot, row)
            if repeat == 0:
                previous.need(np.array_equal(raw["pool_counts"][slot], original_counts)
                              and all(np.array_equal(value[slot], original_readout[k], equal_nan=True) for k,value in selected.items())
                              and tick == owned[index]["original_decision_tick"], "R0 does not exactly match the original archived t11 trajectory")
            decisions[repeat,index] = outcome
            paths.add(tuple(p.values()))
    previous.need(set(decisions) == {(r,i) for r in range(3) for i in sample} and len(paths) == 450,
                  "Incomplete paired physical support")
    return sample, decisions, dict(proof, exact_R0_trajectory_matches=150, exact_all_repeat_input_program_matches=450,
                                   verified_archived_data_repeats=3, unique_within_image_seed_slot_streams=3,
                                   t11_R0_replay_is_extra_data=False,
                                   rehashed_published_artifact_counts=[len(x.checked) for x in (t11_inv,*neutral_inv)])


def disagreement(h, m):
    hh = 1.-np.sum(h*(h-1), axis=1)/(20*19)
    mm = 1.-np.sum(m*(m-1), axis=1)/(3*2)
    hm = 1.-np.sum(h*m, axis=1)/(20*3)
    return np.c_[hh, mm, hm, hm-(hh+mm)*.5, hh-mm]


def details(sample, decisions, counts, subset, margins):
    keys = sorted(subset)
    rows = [sample[i] for i in keys]
    human = np.pad(counts[keys], ((0,0),(0,2)))
    repeats = np.eye(5,dtype=int)[[[decisions[r,i] for r in range(3)] for i in keys]]
    model = repeats.sum(1)
    values = disagreement(human, model)
    cells = {(level,label):np.asarray([row["label"] == label and row["noise_level"] == level for row in rows])
             for level in LEVELS for label in range(3)}
    source = np.array([row["source_id"] for row in rows])
    all_sources = sorted(set(source))
    names = ("human_human", "model_model", "human_model", "cross_excess", "human_minus_model_disagreement")
    def summarize(x):
        return dict(zip(names,map(float,x),strict=True))
    def macro(active):
        return np.mean([values[mask & active].mean(0) for mask in cells.values()], axis=0)
    def sensitivity(data):
        return dict(zip(names,({"min":float(column.min()), "max":float(column.max())} for column in np.asarray(data).T),strict=True))
    conditions = []
    y = np.array([r["label"] for r in rows])
    noise = np.array([r["noise_level"] for r in rows])
    def metrics(pred):
        source_metrics = []
        for (level,label), mask in cells.items():
            p = pred[mask].mean(0)
            h = human[mask].mean(0)/20.
            source_metrics.append((bound.archive.jsd(p.tolist(),h.tolist()),abs(p[label]-h[label])))
        js, acc = np.mean(source_metrics,axis=0)
        bias = float(np.abs((pred-human/20.).mean(0)[:3]).max())
        return dict(choice_jsd=float(js), accuracy_mae=float(acc), max_response_bias=bias,
                    choice_within_original_margin=bool(js <= margins["choice_jsd"]), accuracy_within_original_margin=bool(acc <= margins["accuracy"]),
                    ties=float(pred[:,3].mean()), timeouts=float(pred[:,4].mean()))
    for (level,label), mask in cells.items():
        supports = sorted(set(source[mask]))
        conditions.append(dict(noise=level, label=CLASSES[label], images=int(mask.sum()),
            human_shares=(human[mask].mean(0)/20.).tolist(), model_shares_by_repeat=repeats[mask].mean(0).tolist(),
            model_pooled_R3_shares=(model[mask].mean(0)/3.).tolist(), disagreement=summarize(values[mask].mean(0)),
            source_leave_one_out=sensitivity([values[mask & (source != s)].mean(0) for s in supports])))
    return dict(images=len(keys), sources=len(all_sources), original_human_observations=20*len(keys), actual_native_paths=3*len(keys),
                macro=summarize(macro(np.ones(len(keys),bool))), source_leave_one_out=sensitivity([macro(source!=s) for s in all_sources]),
                original_R1_and_two_followups=[metrics(repeats[:,i]) for i in range(3)], pooled_R3=metrics(model/3.), cells=conditions)


def run(registration, digest, output):
    cpu, wall = time.process_time(), time.perf_counter()
    locked = bound.archive.bind(registration)
    plan = previous.read(registration)
    previous.need(locked["sha256"] == digest and plan["schema"] == SCHEMA and plan["policy"] == POLICY and plan["salt"] == SALT
                  and plan["source"] == bound.archive.bind(__file__) and plan["pooled_human_arrays_opened"] is False
                  and plan["source_0_held_allowed"] is False and not output.exists(), "Require exact prospective zero-fit comparison")
    refs = plan["input_proofs"]
    for p in refs.values():
        previous.checked(p)
    sample, decisions, proof = physical(refs)
    with np.load(previous.checked(refs["targets"]), allow_pickle=False) as z:
        full = z["full"]
    ids = np.flatnonzero(full.sum(1))
    previous.need(full.shape == (540,3) and full.dtype == np.float64 and len(ids) == 420 and set(sample) <= set(ids)
                  and np.isfinite(full).all() and np.all(full >= 0.), "Original pooled target support changed")
    full_count = np.zeros_like(full,dtype=int)
    count = 20*full[ids]/full[ids].sum(1,keepdims=True)
    full_count[ids] = np.rint(count).astype(int)
    previous.need(np.allclose(count, full_count[ids], atol=1.e-10, rtol=0.) and np.all(full_count[ids].sum(1) == 20), "Original denominator changed")
    short = set()
    for label in range(3):
        sources = {r["source_id"] for r in sample.values() if r["label"] == label}
        ordered = sorted(sources,key=lambda s:sha256((SALT+s).encode()).hexdigest())
        short.update(ordered[:4])
    short_ids = {i for i,row in sample.items() if row["source_id"] in short}
    previous.need(len(short) == 12 and len(short_ids) == 60, "Prespecified source-only sensitivity coverage differs")
    results = {name:details(sample,decisions,full_count,ids,plan["original_margins"])
               for name,ids in (("all_150",set(sample)),("fixed_60",short_ids))}
    return bound.publish(output, dict(schema="goal38_K3_t11_archived_repeat_disagreement_v1", status="verified_archived_R3_diagnostic", registration=locked,
        source=bound.archive.bind(__file__), physical_equivalence=proof, exact_same_physical_identity=True, results=results,
        fixed_60_source_ids=sorted(short), held_outcomes_read=False, raw_human_rows_read=False, new_fits=0, new_native_paths=0,
        no_new_R10_claim=True, no_model_promotion=True, goal_complete=False, process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("register").add_argument("--output", required=True, type=Path)
    evaluate = stages.add_parser("evaluate")
    evaluate.add_argument("--registration", required=True, type=Path)
    evaluate.add_argument("--sha256", required=True)
    evaluate.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(lock(args.output) if args.stage == "register" else run(args.registration,args.sha256,args.output)))
