"""Keep binned delivery and its matched reference on the three-repeat panel."""

from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research import joint_conv3_wang_binned as binned
from behavioral.research import joint_conv3_wang_confirm as confirm


BACKEND = "two_gpu_joint_conv3_wang_binned_confirmation_v1"
CIRCUIT_VARIANT = binned.CIRCUIT_VARIANT
DATA = "joint_conv3_wang_paired_binned_R3"
WORKER_SCHEMA = "joint_conv3_wang_binned_confirmation_gpu_report_v1"
ANCHOR, MASKED, TECHNICAL, SEED = confirm.ANCHOR, confirm.MASKED, confirm.TECHNICAL, confirm.SEED
CASE, REFERENCE_CASE, TICKS, PROTECTED = confirm.CASE, confirm.REFERENCE_CASE, confirm.TICKS, confirm.PROTECTED
require, bound, load_archive, verify_anchor = confirm.require, confirm.bound, confirm.load_archive, confirm.verify_anchor
attach_pair, load_capsule = binned.attach_pair, binned.load_capsule


def confirmation_plan(plan):
    validate_plan(plan)
    require(plan["stage"] == DATA and plan["native_execution"] == BACKEND
            and plan["coverage"]["delivery"] in binned.DELIVERY, "Registered binned confirmation required")
    converted = dict(plan, stage=confirm.DATA, native_execution=confirm.BACKEND,
                     batches=[dict(batch, phase=confirm.DATA) if batch["phase"] == DATA else batch
                              for batch in plan["batches"]])
    converted.pop("plan_sha256")
    converted["plan_sha256"] = fingerprint(converted)
    return converted


def dispatch(plan):
    allocation = confirm.dispatch(confirmation_plan(plan))
    return dict(allocation, native_plan_sha256=plan["plan_sha256"])


def preflight_job(job, root):
    plan = job["native_plan"]
    require(job["native_execution"] == BACKEND and job["circuit_variant"] == CIRCUIT_VARIANT
            and job["binned_delivery"] == plan["coverage"]["delivery"],
            "Binned confirmation backend or delivery changed")
    original = dict(job, native_plan=confirmation_plan(plan), native_execution=confirm.BACKEND,
                    circuit_variant=confirm.CIRCUIT_VARIANT)
    allocation = confirm.preflight_job(original, root)
    return dict(allocation, native_plan_sha256=plan["plan_sha256"])


def confirmation_batch(batch):
    return dict(batch, phase=confirm.DATA) if batch is not None and batch["phase"] == DATA else batch


def physical_parameters(plan, batch=None):
    return confirm.physical_parameters(plan, confirmation_batch(batch))


def batch_input(capsule, batch, cfg, job, root):
    if batch["phase"] == DATA and batch["setting"]["evidence_case"] == CASE:
        return binned.batch_input(capsule, dict(batch, phase=binned.DATA), cfg, job, root)
    return confirm.batch_input(capsule, confirmation_batch(batch), cfg, job, root)


def event_payload(capsule, batch, cfg, job, baseline_hz):
    if batch["phase"] == DATA and batch["setting"]["evidence_case"] == REFERENCE_CASE:
        return binned.zero_pulses(cfg), binned.zero_pulses(cfg)
    return binned.event_payload(capsule, batch, cfg, job, baseline_hz)
