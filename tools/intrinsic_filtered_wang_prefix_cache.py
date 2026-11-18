"""W0 intrinsic preparation using only actual, raw-verified R1/R3 prefixes.

--base-repo APPROVED --prepared PREPARED --next-request NEXT --history HISTORY
--account OWNER --output NEW_DIR [--parent-bank BANK] [--active-deployment JOB].
This changes local cache selection/counting only. It never submits or observes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
DEPENDENCIES = {
    "intrinsic_filtered_wang_gpu.py": "422248e6505f5f3840259aa5dbd038d133f8cb8eb3179dea24dda02e9b9464e8",
    "exploratory_filtered_wang_prefix_cache.py": "f9409a14ac8f857b0e3a35013ed7e2a2285d96455bf615716d115d6bb5cb1cd2",
}


def load(name):
    path = HERE/name
    if hashlib.sha256(path.read_bytes()).hexdigest() != DEPENDENCIES[name]:
        raise ValueError("Reviewed prefix/transport dependency changed: "+name)
    spec = importlib.util.spec_from_file_location("_intrinsic_prefix_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load("intrinsic_filtered_wang_gpu.py")
reviewed = load("exploratory_filtered_wang_prefix_cache.py")
adaptive, native = legacy.adaptive, legacy.native
require, read, sha, pin, checked, encoded = (getattr(legacy, key) for key in ("require", "read", "sha", "pin", "checked", "encoded"))
prefix_count, future_output_forecast = reviewed.prefix_count, reviewed.future_output_forecast
_verify_prefixes = reviewed._verify_prefixes  # Exact approved raw/gate decoder; task-independent.


def select_cache(ctx, owner, bank_paths, expected_physics, audit, support):
    require(ctx["task"] == "4class", "This narrow adapter is for the registered W0 intrinsic request")
    for path in bank_paths:
        receipt, bank = pin(path), read(path)
        if receipt["sha256"] == ctx["selected_reference_bank"]["sha256"]:
            continue  # The unchanged intrinsic context authenticates this exact selected bank.
        require(bank.get("schema") == native.BANK_SCHEMA
                and bank.get("baseline_selected_replay_passed") is True
                and bank.get("bridge_lock") == ctx["bridge_lock"]
                and bank.get("selected_head_sha256") == ctx["bridge"]["selected_head_sha256"]
                and bank.get("selected_reference_bank") == ctx["selected_reference_bank"]
                and bank.get("reference_mode") == ctx["bridge"]["mode"]
                and bank.get("selected_reference_repeat_ids") == ctx["bridge"]["selected_reference_repeat_ids"]
                and bank["source"]["sha256"] == sha(HERE/"intrinsic_filtered_wang_gpu.py") == sha(bank["source"]["path"]),
                "Only unchanged actual same-head intrinsic history banks may supply cache")
    source = inspect.getsource(adaptive.select_cache)
    source = legacy.transformed(source, {
        'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]}':
            'allowed_banks = {event["native_bank"]["sha256"] for event in ctx["history_document"]["rounds"]} | {ctx["selected_reference_bank"]["sha256"]}',
        'bank["schema"] == "filtered_wang_verified_class_gain_bank_v1"':
            'bank["schema"] in ("filtered_wang_verified_class_gain_bank_v1", native.BANK_SCHEMA)',
        'bank["baseline_replay_passed"] is True':
            'bank.get("baseline_selected_replay_passed", bank.get("baseline_replay_passed")) is True',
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
            'manifest.update(selected_head_sha256=request["selected_head_sha256"], bridge_lock_sha256=request["bridge_lock_sha256"], cache_policy="independently_verified_intrinsic_R1_R3_prefixes_v1")\n    return manifest, ancestry',
    })
    namespace = dict(adaptive.__dict__, adaptive=adaptive, native=native, _verify_prefixes=_verify_prefixes,
                     checked=checked, read=read, sha=sha, pin=pin)
    exec(compile(source, __file__+":matched_prefixes", "exec"), namespace)
    ordered = reviewed._ordered_parents(bank_paths, ctx["request"]["trials"][0]["repeat_ids"])
    return namespace["select_cache"](ctx, owner, ordered, expected_physics, audit, support)


def prepare_function():
    _, source = legacy.prepare_function()
    source = legacy.transformed(source, {
        'cached_batches = len(cache["physical_prefixes"]) * batches': 'cached_batches = prefix_count(cache) * batches',
        '(*FROZEN, *FROZEN_ADAPTIVE, "intrinsic_filtered_wang_gpu.py", "intrinsic_filtered_wang_native.py", "intrinsic_filtered_wang_hosted_entry.py")':
            '(*FROZEN, *FROZEN_ADAPTIVE, "intrinsic_filtered_wang_gpu.py", "intrinsic_filtered_wang_native.py", "intrinsic_filtered_wang_hosted_entry.py", "exploratory_filtered_wang_prefix_cache.py", "exploratory_filtered_wang_gpu.py", "exploratory_filtered_wang_native.py", "exploratory_filtered_wang_hosted_entry.py", "intrinsic_filtered_wang_prefix_cache.py")',
    })
    namespace = dict(adaptive.__dict__, __file__=__file__, FROZEN_ADAPTIVE=legacy.FROZEN_ADAPTIVE, native=native,
        context=legacy.context, select_cache=select_cache, storage_forecast=legacy.storage_forecast,
        prefix_count=prefix_count, future_output_forecast=future_output_forecast)
    exec(compile(source, __file__+":prepare", "exec"), namespace)
    return namespace["prepare"], source


def verify_dependencies():
    for name, expected in {**DEPENDENCIES, **legacy.FROZEN_ADAPTIVE, **reviewed.legacy.SEALED}.items():
        require(sha(HERE/name) == expected, "Reviewed source dependency changed: "+name)
    require(sha(reviewed.LEGACY) == reviewed.LEGACY_SHA256, "Reviewed raw prefix adapter dependency changed")


def prepare(*args, **kwargs):
    verify_dependencies()
    return prepare_function()[0](*args, **kwargs)


collect = legacy.collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo", "prepared", "next-request", "history", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--account", choices=adaptive.ACCOUNTS, required=True)
    parser.add_argument("--parent-bank", action="append", type=Path, default=[])
    parser.add_argument("--active-deployment", action="append", type=Path, default=[])
    args = parser.parse_args()
    result = prepare(args.base_repo, args.prepared, args.next_request, args.history, args.output, args.account,
        parent_banks=args.parent_bank, active_deployments=args.active_deployment)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
