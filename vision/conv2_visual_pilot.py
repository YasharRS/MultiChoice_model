"""One Conv2-only STDP continuation on disjoint visual TRAIN sources."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import sys


LEVELS = (0., .68, .74, .80, .86, .92)
CLASSES = ("cow", "dog", "horse")
AP = .004


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def plan_views(sources):
    """Reproduce the original seed-zero 80/20 split and split validation by source."""
    require(len(sources) == len({source for source, _ in sources}) == 1122
            and Counter(label for _, label in sources) == {0: 374, 1: 374, 2: 374},
            "Expected the 1122 unique visual TRAIN sources")
    updates, probe, validation = [], [], []
    for label in range(len(CLASSES)):
        group = sorted((i for i, (_, value) in enumerate(sources) if value == label),
                       key=lambda i: sha256(f"0|{sources[i][0]}".encode()).hexdigest())
        held, fit = group[:75], group[75:]
        updates.extend((i, LEVELS[j % len(LEVELS)]) for j, i in enumerate(fit))
        probe.extend((i, 0.) for i in fit[:20])
        validation.extend((i, level, j % 3) for j, i in enumerate(held) for level in LEVELS)
    return updates, probe, validation


def digest_array(value):
    return sha256(value.tobytes(order="C")).hexdigest()


def compare_counts(baseline, candidate, plan):
    """Use matched alpha-10, zero-intercept visual-label diagnostic heads."""
    import numpy as np

    labels = np.asarray([row["label"] for row in plan["diagnostic"]])
    noise = np.asarray([row["noise"] for row in plan["diagnostic"]])
    groups = np.asarray([row["group"] for row in plan["diagnostic"]])
    fit = groups == -1
    require(fit.sum() == 60 and Counter(labels[fit]) == {0: 20, 1: 20, 2: 20},
            "The clean diagnostic training source partition differs")
    arms = {}
    for name, counts in (("protected", baseline), ("Conv2_STDP", candidate)):
        require(counts.shape == (len(labels), 400) and counts.dtype == np.uint32
                and (counts <= 225).all(), "Invalid total first-event counts")
        x = counts.astype(np.float64)
        design = x[fit]
        target = 2. * (labels[fit, None] == np.arange(3)) - 1.
        weight = design.T @ np.linalg.solve(design @ design.T + 10. * np.eye(len(design)), target)
        scores = x @ weight
        unique = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
        silent = counts.sum(axis=1) == 0
        correct = (scores.argmax(axis=1) == labels) & unique & ~silent
        records = []
        for group in (None, 0, 1, 2):
            for level in LEVELS:
                mask = (groups >= 0 if group is None else groups == group) & (noise == level)
                recall = [float(correct[mask & (labels == k)].mean()) for k in range(3)]
                records.append(dict(group=group, noise=level, count=int(mask.sum()),
                                    balanced_accuracy=float(np.mean(recall)), recall=recall,
                                    zero_activity=int(silent[mask].sum())))
        arms[name] = dict(records=records, easy_correct=correct[(groups >= 0) & (noise <= .74)],
                          clean_silent=silent[(groups >= 0) & (noise == 0.)])

    old, new = arms["protected"], arms["Conv2_STDP"]
    gains = [(a["group"], a["noise"], b["balanced_accuracy"] - a["balanced_accuracy"])
             for a, b in zip(old["records"], new["records"], strict=True)]
    hard = {str(group): float(np.mean([gain for g, level, gain in gains if g == group and level >= .86]))
            for group in (None, 0, 1, 2)}
    guards = dict(hard_pooled=hard["None"] > 1e-12,
                  hard_source_stability=min(hard[str(g)] for g in range(3)) >= -1e-12
                  and sum(hard[str(g)] > 1e-12 for g in range(3)) >= 2,
                  easy_levels=all(gain >= -1e-12 for g, level, gain in gains if g is None and level <= .74),
                  no_new_clean_silence=not bool((new["clean_silent"] & ~old["clean_silent"]).any()),
                  no_class_collapse=all(np.mean([r["recall"][k] for r in new["records"]
                                               if r["group"] is None and r["noise"] >= .86]) > 0
                                        for k in range(3)))
    return dict(protected=old["records"], Conv2_STDP=new["records"], high_noise_gain=hard, guards=guards,
                easy_correct_lost=int((old["easy_correct"] & ~new["easy_correct"]).sum()),
                easy_correct_gained=int((new["easy_correct"] & ~old["easy_correct"]).sum()),
                supports_ownTRAIN_diagnostic=all(guards.values()))


def run(job, plan, output, start):
    import numpy as np
    import torch
    from .checkpoints import file_sha256, state_sha256
    from .config import get_task, resolve_roots
    from .frozen_case_cache import bind_input, fingerprint, training_input
    from .frozen_cases import SharedFrozenExtractor, event_summaries, restore_learned_case
    from .preprocessing import S1Transform
    from .research_training import training_sources
    from .training import train_layer

    output = Path(output)
    deadline = start + job["wall_seconds"] - job["save_reserve_seconds"]

    def write(name, value):
        path = output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    def progress(phase, done, total):
        data = dict(phase=phase, done=done, total=total, elapsed_seconds=monotonic() - start,
                    remaining_seconds=max(0., deadline - monotonic()), condition="3class/Conv2_STDP")
        write("progress.json", data)
        print("VISION_TRAIN " + json.dumps(data, separators=(",", ":")), flush=True)

    report = dict(ref=job["kernel_slug"], version_number=1, status="starting",
                  plan_sha256=job["fixture_sha256"], code_sha256=job["bundle_sha256"],
                  human_data_used=False, visual_TEST_pixels_used=False, native_image_paths=0)
    model = None
    try:
        require(torch.cuda.is_available() and torch.version.cuda == "12.8"
                and str(torch.__version__) == "2.11.0+cu128", "Pinned actual CUDA and PyTorch are required")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)))
        require(runtime["capability"] == [7, 5] and "T4" in runtime["gpu"], "Expected actual Tesla T4")
        report["runtime"] = runtime
        write("report.json", report)

        spec = get_task("3class")
        data, _ = resolve_roots()
        rows = training_sources(data, spec)
        sources = [(row["source_id"], row["label"]) for row in rows]
        source_digest = fingerprint(sorted([row["source_id"], row["label"], file_sha256(row["path"]),
                                             file_sha256(row["mask"])] for row in rows))
        require(source_digest == plan["train_sources_digest"], "The original visual TRAIN source or mask changed")
        updates, probe, validation = plan_views(sources)
        diagnostics = [(i, noise, -1) for i, noise in probe] + validation
        require([(r["index"], r["noise"]) for r in plan["updates"]] == updates
                and [(r["index"], r["noise"], r["group"]) for r in plan["diagnostic"]] == diagnostics
                and all(sources[r["index"]] == (r["source_id"], r["label"])
                        for r in plan["updates"] + plan["diagnostic"]), "Visual TRAIN partitions changed")

        expected = plan["checkpoint"]
        weight = bind_input("/kaggle/input", "best.net", expected["checkpoint_sha256"])
        metadata = bind_input("/kaggle/input", "best.json", expected["checkpoint_metadata_sha256"])
        model, identity = restore_learned_case(weight, metadata, spec.task_id, device,
                            expected_metadata_sha256=expected["checkpoint_metadata_sha256"])
        require(identity == expected, "Protected checkpoint or physical activation differs")
        activation = SharedFrozenExtractor.activation_signature(model)
        original = {name: digest_array(value.cpu().numpy()) for name, value in model.state_dict().items()}
        initial_conv2 = model.conv2.weight.detach().cpu().numpy().copy()
        transform = S1Transform("gray_background", timesteps=30)

        def image(row):
            if monotonic() >= deadline:
                raise TimeoutError("Reached the save reserve")
            spikes, audit = training_input(rows[row["index"]], row["noise"], transform)
            require(audit["encoded_sha256"] == row["jpeg_sha256"], "Visual TRAIN JPEG recipe differs")
            return spikes

        canary = []
        for index in plan["canary_positions"]:
            row = plan["diagnostic"][index]
            value = event_summaries(model.extract_conv3(image(row).to(device)))
            actual = {k: digest_array(value[k]) for k in ("global_sum", "regional_sum")}
            require(actual == plan["canary_hashes"][str(index)], "Archived visual TRAIN Conv3 parity failed")
            canary.append(dict(position=index, digests=actual))
        require(len(canary) == 5 and original == {name: digest_array(v.cpu().numpy())
                                                 for name, v in model.state_dict().items()},
                "Canary must leave the protected checkpoint unchanged")
        report.update(status="running", checkpoint=identity, canary=canary,
                      initial_C=float(np.mean(initial_conv2 * (1. - initial_conv2))))
        write("report.json", report)

        class Updates:
            def __len__(self):
                return len(plan["updates"])

            def __getitem__(self, index):
                if self.prepared % 30 == 0:
                    progress("conv2_STDP", self.prepared, len(self))
                if self.prepared in (300, 600):
                    torch.save(model.conv2.weight.detach().cpu(), output / f"partial_conv2_{self.prepared}.pt")
                row = plan["updates"][index]
                spikes = image(row)
                self.prepared += 1
                return spikes, row["label"]

        updates_data = Updates()
        updates_data.prepared = 0
        model.stdp2.update_all_learning_rate(AP, -.75 * AP)
        summary = train_layer(model, updates_data, 2, 1, output / "layer2", seed=0, batch_size=1,
                              save_every=2, stop_c=.001, labels=[row["label"] for row in plan["updates"]],
                              task_id=spec.task_id, preprocessing="gray_background",
                              config=dict(dataset_fingerprint=job["fixture_sha256"],
                                          parent_checkpoint=identity["checkpoint_sha256"], initial_ap=AP))
        progress("conv2_STDP", len(updates), len(updates))
        changed = [name for name, value in model.state_dict().items()
                   if digest_array(value.cpu().numpy()) != original[name]]
        updated_conv2 = model.conv2.weight.detach().cpu().numpy()
        require(set(changed) <= {"conv2.weight"} | {key for key in original if key.startswith("stdp2.")}
                and SharedFrozenExtractor.activation_signature(model) == activation
                and summary["history"][-1]["presentations"] == len(updates),
                "The registered scope or complete training order changed")
        candidate = output / "layer2/saved_l2.net"
        report.update(changed_state_names=changed, changed_weights=int(np.count_nonzero(updated_conv2 != initial_conv2)),
                      conv2_mean_absolute_change=float(np.abs(updated_conv2 - initial_conv2).mean()),
                      parameters=state_sha256(model), training=summary, final_C=summary["final_C"],
                      candidate_sha256=file_sha256(candidate), activation=list(activation),
                      train_sources_digest=source_digest)
        write("report.json", report)
        model.eval()
        counts = []
        for row in plan["diagnostic"]:
            activity = model.extract_conv3(image(row).to(device))
            counts.append(activity.events.sum(dim=(0, 2, 3)).cpu().numpy().astype(np.uint32))
            if len(counts) % 60 == 0 or len(counts) == len(diagnostics):
                progress("visual_TRAIN_validation", len(counts), len(diagnostics))
                temporary = output / "diagnostic_counts.tmp"
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, counts=np.stack(counts))
                temporary.replace(output / "diagnostic_counts.npz")
        require(state_sha256(model) == report["parameters"], "Feature extraction changed trained parameters")
        report.update(status="complete", diagnostic_rows=len(counts),
                      diagnostic_sha256=file_sha256(output / "diagnostic_counts.npz"))
    except Exception as exc:
        report.update(status="partial" if isinstance(exc, TimeoutError) else "failed",
                      failure_type=type(exc).__name__, failure=str(exc))
        if model is not None and "training" not in report and "canary" in report:
            torch.save(model.conv2.weight.detach().cpu(), output / "partial_conv2_final.pt")
        raise
    finally:
        report["elapsed_seconds"] = monotonic() - start
        write("report.json", report)
    return report
