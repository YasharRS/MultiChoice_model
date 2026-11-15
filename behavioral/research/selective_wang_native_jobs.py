"""Recover paired selective-pool endpoints from immutable native requests."""

from hashlib import sha256
import json
from pathlib import Path
import re


REQUEST_KEY = re.compile(r"[0-9a-f]{28}")


def _fingerprint(value):
    encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _job_keys(receipt):
    keys = [receipt["calibration_job"], *receipt["held_jobs"]]
    if (any(not isinstance(key, str) or not REQUEST_KEY.fullmatch(key) for key in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("Evaluation must identify distinct native request keys")
    return keys


def _read_request(work, key):
    request = json.loads((Path(work) / "jobs" / key / "request.json").read_text(encoding="utf-8"))
    # The archive digest is appended after the request key has been formed by the native writer.
    signed = {name: value for name, value in request.items() if name != "rates_sha256"}
    if request.get("schema") != "joint_fit_request_v1" or _fingerprint(signed)[:28] != key:
        raise ValueError(f"Native request contents do not match the frozen key {key}")
    return request


def _check_request(request, key, phase, indices, seeds, task, aliases, receipt):
    if (request["phase"] != phase or request["indices"] != list(indices)
            or request["seeds"] != list(seeds) or request["task"] != task
            or not set(aliases.values()) <= set(request["arms"])
            or ("binding" in receipt and request.get("binding") != receipt["binding"])):
        raise ValueError(f"Native {phase} request {key} does not match the locked evaluation")
    slots = request.get("slots", request.get("replica_slots", range(len(indices))))
    if len(slots) != len(indices) or len(set(slots)) != len(slots) or any(type(slot) is not int or slot < 0 for slot in slots):
        raise ValueError(f"Invalid native slot packing for {key}")
    return dict(zip(indices, slots, strict=True))


def _matches_legacy_plan(plan, request):
    # Earlier dispatcher versions kept the physical contract rather than the request-file digest.
    arms = request["arms"]
    slots = request.get("slots", request.get("replica_slots", list(range(len(request["indices"])))))
    return (all(plan[key] == request[key] for key in ("task", "phase", "indices", "seeds"))
            and plan["slots"] == slots and plan["controls"] == request.get("controls", True)
            and plan["binding_sha256"] == _fingerprint(request.get("binding"))
            and plan["physical_rate_sha256"] == {name: arm["array_sha256"] for name, arm in arms.items()}
            and set(plan["arms"]) == set(arms)
            and all(all(arms[name]["params"][field] == value for field, value in spec.items())
                    for name, spec in plan["arms"].items()))


def _verify_remote_result(work, key, result, request):
    if result.get("schema") != "joint_fit_result_v1":
        return  # Injected and local endpoint providers do not use this CUDA receipt.
    job = Path(work) / "jobs" / key
    request_hash = sha256((job / "request.json").read_bytes()).hexdigest()
    for path in (job / "gpu").glob("*/plan.json"):
        payload = path.read_bytes()
        if sha256(payload).hexdigest() == result["plan_sha256"]:
            plan = json.loads(payload)
            bound = (plan["request_sha256"] == request_hash if "request_sha256" in plan
                     else _matches_legacy_plan(plan, request))
            if bound and plan["work_sha256"] == result["work_sha256"]:
                return
    raise ValueError(f"Verified CUDA result is not bound to its frozen request {key}")


def _collect_bank(legacy, result, name, key, task, slots, seeds, held_repeat):
    if result.get("task", task) != task:
        raise ValueError(f"Native result task does not match request {key}")
    expected = {(image, repeat) for image in slots for repeat in range(len(seeds))}
    bank = {}
    for row in legacy.endpoints(result, name):
        image, repeat = row["index"], row["repeat"]
        item = (image, repeat)
        if (type(image) is not int or type(repeat) is not int or item not in expected or item in bank
                or row.get("slot", slots[image] % 20) != slots[image] % 20
                or row.get("seed", seeds[repeat]) != seeds[repeat]):
            raise ValueError(f"Unexpected, duplicate, or unpaired native endpoint in {key}/{name}")
        bank[item] = dict(row, repeat=repeat if held_repeat is None else held_repeat, seed=seeds[repeat])
    if bank.keys() != expected:
        raise ValueError(f"Missing complete native endpoint coverage in {key}/{name}")
    return [bank[item] for item in sorted(expected)]


def evaluation_failures(legacy, work, receipt):
    """Return terminal native failures so a monitor need not wait for their endpoints."""
    return {key: failure for key in _job_keys(receipt)
            if (failure := legacy.technical_failure(work, key)) is not None}


def collect_evaluation(legacy, work, receipt, split, seeds, *, task=None):
    """Return logical-arm endpoint banks once every frozen job is complete.

    The receipt supplies one calibration job, one held job per paired seed,
    and a mapping from logical arms to physical arms. Missing or terminally
    failed jobs produce no partially scored endpoint banks.
    """
    keys = _job_keys(receipt)
    seeds = tuple(seeds)
    if len(seeds) != 3 or len(set(seeds)) != 3 or len(keys) != 4 or any(
            type(seed) is not int or not 0 < seed < 2 ** 32 for seed in seeds):
        raise ValueError("Evaluation needs one calibration and three distinct paired held jobs")
    aliases = receipt.get("aliases", receipt.get("identical_arm_aliases"))
    if not isinstance(aliases, dict) or "reference" not in aliases:
        raise ValueError("The locked arm aliases must include the reference")
    in_sample = (split.get("descriptive") is True and receipt.get("binding", {}).get("mode") == "descriptive"
                 and set(split["train"]) == set(split["held"]))
    if not in_sample and set(split["train_panel"]) & set(split["held"]):
        raise ValueError("A held image cannot be part of native observer calibration")
    requests = [_read_request(work, key) for key in keys]
    task = requests[0]["task"] if task is None else task
    calibration_seeds = receipt.get("calibration_seeds", requests[0]["seeds"])
    if not calibration_seeds or len(set(calibration_seeds)) != len(calibration_seeds) or any(
            type(seed) is not int or not 0 < seed < 2 ** 32 for seed in calibration_seeds):
        raise ValueError("Native observer calibration requires distinct seeds")
    groups = [("calibration", split["train_panel"], calibration_seeds, None)]
    groups.extend(("held", split["held"], (seed,), repeat) for repeat, seed in enumerate(seeds))
    slot_maps = [_check_request(request, key, phase, indices, group_seeds, task, aliases, receipt)
                 for request, key, (phase, indices, group_seeds, _) in zip(requests, keys, groups, strict=True)]
    if any(slots != slot_maps[1] for slots in slot_maps[2:]):
        raise ValueError("Held image packing changed across paired native seeds")

    results = [legacy.result(work, key) for key in keys]
    if any(result is None for result in results):
        return None
    paths = {name: [] for name in aliases}
    for result, key, request, slots, (_, _, group_seeds, repeat) in zip(
            results, keys, requests, slot_maps, groups, strict=True):
        _verify_remote_result(work, key, result, request)
        acquired = {name: _collect_bank(legacy, result, name, key, task, slots, group_seeds, repeat)
                    for name in dict.fromkeys(aliases.values())}
        for logical, actual in aliases.items():
            paths[logical].extend(dict(row, arm=logical) for row in acquired[actual])
    return paths
