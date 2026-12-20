"""Reconstruct native configuration without starting Brian. --execute launches new CUDA batches."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import shutil
import sys
from replay import HERE, ROOT, read, verify_release, check_inputs


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["3class", "4class"], required=True)
    parser.add_argument("--worker", type=int, choices=[0, 1])
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    task = args.task
    three = task == "3class"
    if three != (args.worker is not None):
        parser.error("Only the three-choice protocol requires --worker")
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or out.is_relative_to(args.assets.resolve()):
        parser.error("Choose a new output outside the repository and inputs")
    verify_release(task, args.assets, inputs_only=True)
    sys.path[:0] = [str(HERE / "runtime"), str(HERE / task)]
    from native_session import NativeSession, batches_for, file_sha, native_seed

    out.mkdir(parents=True, exist_ok=False)
    data = args.assets.resolve() / task
    source = out / "source"
    source.mkdir()
    source_files = read(HERE / "source_sha256.json")
    original = HERE / "runtime/native_source"
    # Copy only the pinned Python files, excluding caches and local extras.
    for name in source_files:
        file = ROOT / name
        if file.is_relative_to(original) and file.suffix == ".py":
            target = source / file.relative_to(original)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    inputs = source / "inputs"
    inputs.mkdir()
    for suffix, file in [(".npz", "input_capsule.npz"), ("_pools.npz", "selected_pools.npz")]:
        # The three-choice compiler used a distinct initialization capsule.
        # Actual launches always use the selected 142-member input below.
        src = HERE / task / ("compile_" + task + suffix) if three else data / file
        shutil.copyfile(src, inputs / (task + suffix))
    k = int(task[0])
    protocol = read(HERE / task / "protocol.json")
    spec = read(HERE / task / "compilation.json")
    images = list(range(k * 180))
    batches = batches_for(images)
    registration = dict(
        schema="portable_fresh_simulation_v1",
        source_commit=spec["source_commit"],
        source_members_sha256={p.relative_to(source).as_posix(): file_sha(p)
                               for p in sorted(source.rglob("*")) if p.is_file()},
        all_neuron_coefficients_one=True, Gaussian_sigma_hz=0, Softmax_temperature=1, bias=0,
        tasks={task: dict(total_neurons=1000 * k, pool_size=120 * k, seed_base=spec["seed_base"],
                          candidates=[spec["first_candidate"]], batches=batches)})
    (source / "run_registration.json").write_text(json.dumps(registration, indent=2), encoding="utf8")
    if three:
        from locked_r10_session import LockedR10Session
        partition = protocol["workers"][args.worker]
        repeats = partition["repeat_ids"]
        session = LockedR10Session(source, out, task)
        session.worker_id = args.worker
        session.visible_device = str(partition["physical_gpu"])
        session.expected_data_launches = partition["native_data_launches"]
        session.registered_repeat_ids = repeats
        session.original_cap = dict(session.cap)
        session.original_identity = dict(session.engine_identity)
        parameters = protocol["parameters"]
        session.validation_fixed_parameters = parameters
        session.validation_fixed_mu0 = protocol["mu0"]
        entry = dict(protocol["candidate"], capsule="input_capsule.npz", pools="selected_pools.npz")
        session.install_input(entry, data)
    else:
        repeats = protocol["repeat_ids"]
        session = NativeSession(source, out, task)
        parameters = protocol["native_parameters"]
    _, effective = session.canonical_parameters(parameters)
    rates = check_inputs(task, data)
    seeds = [native_seed(spec["data_seed_base"], r, b) for r in repeats for b in range(len(batches))]
    assert len(set(seeds)) == len(seeds) == (25 if three else 60)
    config = dict(session.config.to_dict(), w_plus=effective["w_plus"], w_minus=effective["w_minus"])
    report = dict(config=config, parameters=effective, mu0=protocol["mu0"], task=task, seeds=seeds, repeats=repeats,
                  images=len(rates), pool_size=session.config.pool_size, execution_requested=args.execute)
    (out / "configuration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))
    if not args.execute:
        return
    if three:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != session.visible_device:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to this worker's registered physical GPU")
        session.prepare()
        session.install_input(entry, data)
    path = session.run_dataset(candidate_id="locked142" if three else "prelocked_fourclass_R10",
                               parameters=parameters, mu0=protocol["mu0"], image_ids=images,
                               repeat_ids=repeats, seed_base=spec["data_seed_base"], label="new_simulation")
    manifest = read(path / "dataset_manifest.json")
    assert manifest["status"] == "complete_verified"
    assert [row["seed"] for row in manifest["batches"]] == seeds
    print(path)


if __name__ == "__main__":
    main()
