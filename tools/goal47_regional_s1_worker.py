"""Goal 47 notebook extension for paired reference and regional S1 timing."""


def measure_conv3_pair(model, reference_wave, regional_wave):
    """Use the exact archived first-crossing rule and measure downstream changes."""
    import torch
    from vision.frozen_cases import event_summaries
    from vision.model import Conv3Activity, _latched_first_crossings

    def extract(wave):
        raw, flags, _ = model.intermediate(wave)[3]
        cumulative, events = _latched_first_crossings(flags)
        summaries = event_summaries(Conv3Activity(raw, cumulative, events))
        return summaries, raw[-1].clone(), flags[-1].clone(), cumulative[-1].clone()

    reference, raw0, flags0, support0 = extract(reference_wave)
    regional, raw1, flags1, support1 = extract(regional_wave)
    diagnostic = dict(
        final_raw_changes=int(torch.count_nonzero(raw0 != raw1)),
        final_raw_max_abs=float((raw0 - raw1).abs().max()),
        final_threshold_changes=int(torch.count_nonzero(flags0 != flags1)),
        full_first_event_removed=int(torch.count_nonzero((support0 == 1) & (support1 == 0))),
        full_first_event_added=int(torch.count_nonzero((support0 == 0) & (support1 == 1))),
    )
    return reference, regional, diagnostic


def extract_regional(fixture, run, output, scratch, support_filter=None):
    import numpy as np
    from PIL import Image
    import torch
    import SpykeTorch
    from vision.checkpoints import state_sha256
    from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
    from vision.preprocessing import S1Transform
    from vision.telemetry import GPUMonitor

    check(all(Path(module.__file__).resolve().is_relative_to(scratch.resolve())
              for name, module in sys.modules.items()
              if name.split(".")[0] in ("vision", "SpykeTorch") and getattr(module, "__file__", None)),
          "Source imported outside the pinned archive")
    check(torch.cuda.is_available() and torch.version.cuda == "12.8" and str(torch.__version__) == "2.11.0+cu128",
          "The pinned Torch/CUDA runtime is required")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    devices = list(range(min(2, torch.cuda.device_count())))
    check(devices and all(torch.cuda.get_device_capability(index) == (7, 5) for index in devices),
          "No actual T4 GPU is available")
    names = [torch.cuda.get_device_name(index) for index in devices]
    weights, metadata, load = asset_loader(fixture, scratch)
    expected = fixture["model"]
    check(digest(weights) == expected["checkpoint_sha256"]
          and digest(metadata) == expected["checkpoint_metadata_sha256"], "Original trained weights differ")
    report_path = output / "report.json"
    run.update(status="running", torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
               gpu_devices=names, fixture_sha256=sha256(canonical(fixture)).hexdigest(),
               checkpoint=expected, published_chunks=[], completed=0, blank_checks=[])
    save(report_path, run)
    mutex = Lock()

    def worker(index):
        rows = fixture["rows"][index::len(devices)]
        device = torch.device(f"cuda:{index}")
        with torch.cuda.device(device), torch.inference_mode():
            model, identity = restore_learned_case(weights, metadata, fixture["task"], device,
                                                    expected_metadata_sha256=expected["checkpoint_metadata_sha256"])
            check(identity == expected, "Physical SNN identity differs")
            activation = SharedFrozenExtractor.activation_signature(model)
            transform = S1Transform("gray_background", timesteps=30)
            alternative = support_filter(transform) if support_filter is not None else None

            def compare(image):
                wave = transform(image).to(device)
                if alternative is None:
                    regional_wave = regional_first_spikes(wave)
                    check(torch.equal(wave[-1], regional_wave[-1]) and torch.equal(
                        wave.flatten(1).sum(1), regional_wave.flatten(1).sum(1)),
                        "Regional timing changed the S1 event support or bin budget")
                    filter_counts = {}
                else:
                    filtered, seen, removed = alternative.paired(image)
                    regional_wave = filtered.to(device)
                    filter_counts = dict(contrast_pixels=seen, unsupported_contrast_pixels=removed,
                                         original_S1_events=int(wave[-1].sum()), candidate_S1_events=int(regional_wave[-1].sum()))
                    check(wave.shape == regional_wave.shape and 0 <= removed <= seen,
                          "The support filter changed the pinned S1 geometry or recorded invalid pixel counts")
                moved = int((wave.sum(0) != regional_wave.sum(0)).count_nonzero())
                original, regional, diagnostic = measure_conv3_pair(model, wave, regional_wave)
                return original, regional, moved, diagnostic, filter_counts

            blank_reference, blank_regional, blank_moves, blank_conv3, blank_pixels = compare(Image.new("L", (256, 256), 127))
            check(blank_moves == 0 and not blank_reference["regional_sum"].any()
                  and not blank_regional["regional_sum"].any() and not any(blank_conv3.values()) and not any(blank_pixels.values()),
                  "Blank frame acquired activity")
            with mutex:
                run["blank_checks"].append(dict(device=index, reference=array_identity(blank_reference["regional_sum"]),
                    regional=array_identity(blank_regional["regional_sum"])))
                save(report_path, run)
            for start in range(0, len(rows), 12):
                batch = rows[start:start + 12]
                reference_counts, regional_counts, proof = [], [], []
                for row in batch:
                    payload = load(row)
                    check(sha256(payload).hexdigest() == row["jpeg_sha256"], "Original image SHA256 differs")
                    with Image.open(BytesIO(payload)) as image:
                        check(image.size == (256, 256) and image.format == "JPEG", "Original JPEG geometry differs")
                        original, regional, moved, downstream, filter_counts = compare(image)
                    actual = {key: array_identity(original[key]) for key in ("global_sum", "regional_sum")}
                    check(actual == row["expected_conv3"], f"Archived Conv3 parity failed at image {row['index']}")
                    reference_counts.append(original["regional_sum"].reshape(30, 400, 9))
                    regional_counts.append(regional["regional_sum"].reshape(30, 400, 9))
                    proof.append(dict(index=row["index"], jpeg_sha256=row["jpeg_sha256"], conv3=actual,
                        regional_conv3={key: array_identity(regional[key]) for key in ("global_sum", "regional_sum")},
                        moved_s1_events=moved, downstream=downstream, **filter_counts))
                path = output / f"gpu{index}_{start:03}.npz"
                with path.open("xb") as stream:
                    np.savez_compressed(stream, index=np.array([row["index"] for row in batch], dtype=np.int64),
                                        reference_coarse=np.stack(reference_counts),
                                        regional_coarse=np.stack(regional_counts))
                with mutex:
                    run["completed"] += len(batch)
                    run["published_chunks"].append(dict(file=path.name, sha256=digest(path), rows=proof, device=index))
                    save(report_path, run)
                    print("WANG_PROGRESS " + json.dumps(dict(
                        phase="extracting_regional_S1_Conv3", task=fixture["task"], condition=fixture["shard"],
                        stage_samples_done=run["completed"], stage_samples_total=run["planned"])), flush=True)
            check(state_sha256(model) == identity["parameter_sha256"]
                  and SharedFrozenExtractor.activation_signature(model) == activation,
                  "Frozen SNN parameters or thresholds changed")
        return index

    monitor = GPUMonitor(run["ref"], 1, output, interval_seconds=5).start()
    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            done = list(pool.map(worker, devices))
    finally:
        monitor.stop()
    check(done == devices and run["completed"] == run["planned"] and len(run["blank_checks"]) == len(devices),
          "Incomplete paired Conv3 extraction")
    run.update(status="complete", weights_unchanged=True, exact_Conv3_replayed=True,
               s1_support_and_bin_budgets_preserved=support_filter is None,
               downstream_Conv3_is_measured=True)


def execute_regional(fixture, job, source, vendor, output, support_filter=None):
    started = monotonic()
    output.mkdir(parents=True, exist_ok=False)
    schema = "goal47_regional_s1_extraction_v1" if support_filter is None else "goal47_local_support_s1_extraction_v1"
    run = dict(schema=schema, ref=job["ref"], version_number=1,
               task=fixture["task"], shard=fixture["shard"], planned=len(fixture["rows"]),
               encoder_sha256=job["encoder_sha256"], status="starting", snn_training=False, native_paths=0)
    save(output / "report.json", run)
    try:
        check(sha256(canonical(fixture)).hexdigest() == job["fixture_sha256"], "Embedded fixture differs")
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[var] = "1"
        with TemporaryDirectory(prefix="goal47-regional-s1-") as name:
            scratch = Path(name)
            unpack(source, job["source_sha256"], scratch)
            unpack(vendor, job["vendor_sha256"], scratch / "_vendor")
            sys.path[:0] = [str(scratch / "_vendor"), str(scratch)]
            extract_regional(fixture, run, output, scratch, support_filter)
    except Exception as error:
        run.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        run["wall_seconds"] = monotonic() - started
        save(output / "report.json", run)
