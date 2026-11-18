"""Prepare the same exploratory request with verified R1/R3 physical prefixes.

Only local cache selection/counting changes. Frozen workers, numerical sources,
fresh technical gates, intrinsic proposals and independent collector stay exact.
No command submits, uploads or observes a job.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
LEGACY=HERE/"exploratory_filtered_wang_gpu.py"
LEGACY_SHA256="f0259ef1fa32938b48b77e42b6b39e83982055a2345e17bb993f559cb16c848d"
if hashlib.sha256(LEGACY.read_bytes()).hexdigest()!=LEGACY_SHA256:
    raise ValueError("Sealed exploratory preparer changed")
_spec=importlib.util.spec_from_file_location("_matched_prefix_exploratory",LEGACY)
legacy=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(legacy)
adaptive,intrinsic,native=legacy.adaptive,legacy.intrinsic,legacy.native
require,read,sha,pin,checked,encoded=(getattr(legacy,name) for name in ("require","read","sha","pin","checked","encoded"))


def prefix_count(cache):
    count=0
    for item in cache["physical_prefixes"].values():
        repeats=item["repeat_ids"]
        require(repeats and all(type(value) is int for value in repeats)
                and repeats==sorted(set(repeats)) and set(repeats)<={0,1,2},"Only actual distinct R1/R3 cache prefixes are allowed")
        count+=len(repeats)
    return count


def future_output_forecast(task,trial_count,repeat_ids,cache):
    require(repeat_ids in ([0],[0,1,2]),"Registered R1/R3 only")
    fresh=trial_count*len(repeat_ids)-prefix_count(cache)
    require(fresh>=0,"Cache prefixes exceed physical request")
    members={}
    for parent in cache["parents"]:
        for item in parent["files"]:
            require(item["name"] not in members or members[item["name"]]==item,"Conflicting identical cache path")
            members[item["name"]]=item
    imported=sum(item["bytes"] for item in members.values())
    forecast=int(1.5*(fresh*(13 if task=="3class" else 18)*2**20+len(repeat_ids)*9*2**20))
    return dict(fresh_output_forecast_bytes=forecast,imported_cache_output_bytes=imported,
        total_output_forecast_bytes=forecast+imported,cross_job_local_payload_deduplication_assumed=False,
        cached_physical_repeat_prefixes=prefix_count(cache),fresh_physical_repeat_prefixes=fresh)


def _verify_prefixes(ctx,record,doc,archive,overlay,repeats,audit,support):
    """Re-decode raw data/controls and runtime/seed/slot arguments read-only."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    from behavioral.research.final_wang_native import load_archive
    registration,job,plan,evidence,gain=audit.archived_inputs(doc["preflight"]["path"],ctx["task"],doc["plan"])
    require(plan==checked(ctx["baseline"]["paired_plan"]) and job["geometry"]==ctx["base"]["geometry"]
            and job["native_protocol"]==ctx["base"]["native_protocol"],"Cached raw physical plan/geometry/protocol differs")
    spec=record["class_gain_spec"]
    gpu=audit.gpu
    original_batch,original_trial,original_scan=gpu.batch_identity,gpu.trial_identity,audit.scan_identity
    gpu.batch_identity=lambda mode,*args,**kwargs:support.gain_identity(original_batch(mode,*args,**kwargs),
        support.zero_gain_spec(int(ctx["task"][0])) if mode=="anchor" else spec,mode=mode)
    gpu.trial_identity=lambda *args,**kwargs:support.gain_identity(original_trial(*args,**kwargs),spec)
    audit.scan_identity=lambda *args,**kwargs:support.gain_identity(original_scan(*args,**kwargs),spec)
    try:
        with threadpool_limits(limits=1):
            seeds={plan["repeats"][repeat]["seed"] for repeat in repeats}
            approvals=audit.sized.audit_seed_replay(archive,job,plan,evidence,gain,
                audit.verified_kinetic_sources(overlay),required_seeds=seeds)
            physical,protocols,arms=audit.verify_trial(archive,approvals,record["intrinsic_parameters"],tuple(repeats),"all",[25.],
                job,plan,support.scale_data_evidence(evidence,spec),gain)
            arm=arms[25.]
            require(physical==record["physical_trial_identity"] and all(row["eligible"] for row in arm["controls"]),
                    "Cached raw prefix has a foreign physical identity or incomplete/ineligible controls")
            rows=audit.verify_rows(arm["outputs"],arm["streams"],job["geometry"],tuple(repeats))
            require(rows==[row for row in checked(record["endpoints"]) if row["repeat"] in repeats],
                    "Cached raw first-crossing endpoints/seedslots differ from independent bank")
            names=set()
            for repeat in repeats:
                prefix=f"wang_fit/native/trials/{physical}/repeat-{repeat:02d}/"
                members={name for name in archive.verified if name.startswith(prefix)}
                required={prefix+f"batch-{i:04d}/verified.json" for i in range(len(plan["repeats"][repeat]["batches"]))}
                required.update(prefix+f"control-{i}/verified.json" for i in range(2))
                proofs={name for name in members if name.endswith("/verified.json")}
                require(proofs==required,"Every reused prefix needs ALL actual data and TWO gain-bound controls")
                for name in sorted(proofs):
                    proof=read(archive.verified[name])
                    require(proof["class_gain_spec"]==spec,"Cached raw proof class head changed")
                    raw=load_archive(archive.verified[name.removesuffix("verified.json")+proof["activity"]])
                    require(np.array_equal(raw["class_log_gains"],spec["class_log_gains"])
                            and np.array_equal(raw["class_multipliers"],spec["multipliers"]),"Cached raw class vector changed")
                names.update(members)
            return names
    finally:
        gpu.batch_identity,gpu.trial_identity,audit.scan_identity=original_batch,original_trial,original_scan


def _ordered_parents(paths,requested):
    """Registered tiers are nested prefixes; the longest same-identity bank wins."""
    def order(path):
        bank=read(path)
        available=max((len(set(row["repeat_ids"])&set(requested)) for row in bank["records"]),default=0)
        return -available,pin(path)["sha256"]
    return sorted(paths,key=order)


def select_cache(ctx,owner,bank_paths,expected_physics,audit,support):
    require(ctx["task"]=="3class","This additive preparer is scoped to the registered K3 exploration")
    for path in bank_paths:
        receipt,bank=pin(path),read(path)
        if receipt["sha256"]==ctx["working_reference_bank"]["sha256"]:
            continue
        native.validate_flags(bank)
        require(bank["schema"]==native.BANK_SCHEMA and bank["baseline_working_replay_passed"] is True
                and bank["working_reference"]==ctx["working_reference"]
                and bank["working_head_sha256"]==ctx["reference"]["working_head_sha256"]
                and bank["source"]["sha256"]==sha(LEGACY)==sha(bank["source"]["path"]),"Only authenticated same-working-head history banks may supply cache")
    source=inspect.getsource(adaptive.select_cache)
    source=intrinsic.transformed(source,{
        'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]}':
            'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]} | {ctx["working_reference_bank"]["sha256"]}',
        'bank["schema"] == "filtered_wang_verified_class_gain_bank_v1"':
            'bank["schema"] in ("filtered_wang_verified_class_gain_bank_v1", native.BANK_SCHEMA)',
        'bank["baseline_replay_passed"] is True':'bank.get("baseline_working_replay_passed", bank.get("baseline_replay_passed")) is True',
        '{k: v for k, v in old.items() if k != "trials"} == {k: v for k, v in request.items() if k != "trials"}':
            'all(old.get(k) == request[k] for k in adaptive.NATIVE_FIELDS-{"schema", "trials", "scope"})',
        '"seed_slot_and_full_coverage_verified", "baseline_replay_passed", "actual_native_execution"':
            '"seed_slot_and_full_coverage_verified", "actual_native_execution"',
        '            validation = checked(record["native_validation"])':
            '            validation = checked(record["native_validation"])\n'
            '            require(record["native_validation_sha256"] == record["native_validation"]["sha256"] and validation.get("synthetic") is False and validation.get("fantasy") is False, "Actual unchanged native validation required for every reused prefix")',
        '            rows = [x for x in checked(record["endpoints"]) if x["repeat"] == 0]\n'
        '            require(len(rows) == (540 if task == "3class" else 720)\n'
        '                    and {x["index"] for x in rows} == set(range(len(rows))), "Partial cached native coverage")\n'
        '            prefix = f"wang_fit/native/trials/{physical}/repeat-00/"\n'
        '            names = {name for name in archive.verified if name.startswith(prefix)}\n'
        '            required = {prefix+f"batch-{i:04d}/verified.json" for i in range(len(plan["repeats"][0]["batches"]))}\n'
        '            required.update({prefix+f"control-{i}/verified.json" for i in range(2)})\n'
        '            require(required <= names, "Complete data and gain-bound control prefixes are required")\n'
        '            keep.update(names)\n'
        '            selected[physical] = dict(parent=remote, bank=bank_pin, repeat_ids=[0], class_gain_spec=trial["class_gain_spec"])':
            '            require(record["repeat_ids"] in ([0],[0,1,2]) and all(type(r) is int for r in record["repeat_ids"]), "Only actual validated R1/R3 parents")\n'
            '            repeats=[r for r in trial["repeat_ids"] if r in record["repeat_ids"]]\n'
            '            names=_verify_prefixes(ctx,record,doc,archive,overlay,repeats,audit,support)\n'
            '            keep.update(names)\n'
            '            selected[physical] = dict(parent=remote, bank=bank_pin, repeat_ids=repeats, class_gain_spec=trial["class_gain_spec"])',
        'return manifest, ancestry':
            'manifest.update(working_head_sha256=request["working_head_sha256"], exploratory_registration_sha256=request["exploratory_registration_sha256"], cache_policy="independently_verified_matched_R1_R3_prefixes_v1", **native.flags())\n    return manifest, ancestry',
    })
    namespace=dict(adaptive.__dict__,adaptive=adaptive,native=native,_verify_prefixes=_verify_prefixes,checked=checked,read=read,sha=sha,pin=pin)
    exec(compile(source,__file__+"::matched_prefixes","exec"),namespace)
    ordered=_ordered_parents(bank_paths,ctx["request"]["trials"][0]["repeat_ids"])
    return namespace["select_cache"](ctx,owner,ordered,expected_physics,audit,support)


def prepare_function():
    _,source=legacy.prepare_function()
    source=intrinsic.transformed(source,{
        'cached_batches = len(cache["physical_prefixes"]) * batches':
            'cached_batches = prefix_count(cache) * batches',
        'source_modules={name: pin(HERE/name) for name in (*FROZEN, *intrinsic.FROZEN_ADAPTIVE, *SEALED, "exploratory_filtered_wang_gpu.py", "exploratory_filtered_wang_native.py", "exploratory_filtered_wang_hosted_entry.py")}':
            'source_modules={name: pin(HERE/name) for name in (*FROZEN, *intrinsic.FROZEN_ADAPTIVE, *SEALED, "exploratory_filtered_wang_gpu.py", "exploratory_filtered_wang_native.py", "exploratory_filtered_wang_hosted_entry.py", "exploratory_filtered_wang_prefix_cache.py")}',
    })
    namespace=dict(adaptive.__dict__,__file__=__file__,intrinsic=intrinsic,SEALED=legacy.SEALED,native=native,
        context=legacy.context,select_cache=select_cache,storage_forecast=intrinsic.storage_forecast,
        prefix_count=prefix_count,future_output_forecast=future_output_forecast)
    exec(compile(source,__file__+"::prepare","exec"),namespace)
    return namespace["prepare"],source


def prepare(*args,**kwargs):
    require(sha(LEGACY)==LEGACY_SHA256,"Sealed exploratory preparer changed")
    for name,expected in {**legacy.SEALED,**intrinsic.FROZEN_ADAPTIVE}.items():
        require(sha(HERE/name)==expected,"Sealed dependency changed: "+name)
    return prepare_function()[0](*args,**kwargs)


collect=legacy.collect


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo","prepared","next-request","history","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--account",choices=legacy.ACCOUNTS,required=True)
    parser.add_argument("--parent-bank",action="append",type=Path,default=[])
    parser.add_argument("--active-deployment",action="append",type=Path,default=[])
    args=parser.parse_args()
    result=prepare(args.base_repo,args.prepared,args.next_request,args.history,args.output,args.account,
        parent_banks=args.parent_bank,active_deployments=args.active_deployment)
    print(json.dumps(result))


if __name__=="__main__":
    main()
