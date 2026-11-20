"""Validate the physical rate packet against the actual Wang input contract.

Only the pure Python configuration and RateSchedule classes are imported. No
network is constructed or run. All original images are packed in batches of
20; rates are already physical Hz and must bypass old evidence/gain scaling.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from input_generator import (DT_MS, ON_MS, OFF_MS, DURATION_MS, TICK_EDGES, SECONDS,
    SEED, load_capsule, bin_rates, materialize_schedule)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/poisson_input_comparison_20261120_01"
TARGET = ROOT.parent/"Multi Alternative Decision-Making/Multichoice_goal38_restart/decision"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    target_paths = [TARGET/"inputs.py", TARGET/"config.py"]
    hashes = {str(path): digest(path) for path in target_paths}
    RateSchedule = load_module("verified_wang_input_contract", target_paths[0]).RateSchedule
    WangConfig = load_module("verified_wang_config_contract", target_paths[1]).WangConfig
    tasks = []
    for task in ("3class", "4class"):
        report = read(OUT/task/"report.json")
        assert report["status"] == "complete_verified" and report["Wang_network_runs"] == 0
        assert report["generator_code_sha256"] == digest(HERE/"input_generator.py")
        assert report["comparison_code_sha256"] == digest(HERE/"compare_inputs.py")
        for path, expected in report["previous_analysis_source_sha256"].items():
            assert digest(path) == expected
        assert digest(report["source_input"]) == report["source_input_sha256"]
        assert digest(report["source_model"]) == report["source_model_sha256"]
        capsule_path = OUT/"handoff"/task/"input_capsule.npz"
        capsule = load_capsule(capsule_path)
        assert not any(token in key.lower() for key in capsule for token in ("human", "decision_time", "reaction_time", "target", "true_label"))
        n, _, k = capsule["weighted_first_event_by_bin"].shape
        config = WangConfig(k, batch_size=20, dt_ms=DT_MS, duration_ms=DURATION_MS,
                            stim_on_ms=ON_MS, stim_off_ms=OFF_MS, total_neurons=k*1000)
        assert config.pool_size == report["native_population_size"]
        covered, batches = set(), 0
        highest_probability = 0.
        for mode in ("poisson_only", "gaussian_poisson"):
            for start in range(0, n, 20):
                real = np.arange(start, min(start+20, n))
                ids = np.full(20, -1, dtype=int)
                ids[:len(real)] = real
                values = materialize_schedule(capsule, ids, 0, mode=mode)
                schedule = RateSchedule(values, dt_ms=DT_MS)
                packed = schedule.packed(config).reshape(len(values), 20, k+1)
                np.testing.assert_array_equal(packed[:, :, :k], values)
                assert not packed[:, :, k].any()
                assert not values[:TICK_EDGES[0]].any() and not values[TICK_EDGES[-1]:].any()
                if len(real) < 20:
                    assert not values[:, len(real):].any()
                bins = bin_rates(capsule, ids, 0, mode=mode)
                np.testing.assert_array_equal(values[TICK_EDGES[:-1]], bins.transpose(1, 0, 2))
                np.testing.assert_allclose(values.sum(0)*DT_MS/1000, (bins*SECONDS[None, :, None]).sum(1), atol=2e-10, rtol=0)
                if mode == "poisson_only":
                    expected = capsule["weighted_first_event_by_bin"][real].sum(1)
                    np.testing.assert_allclose((bins[:len(real)]*SECONDS[None, :, None]).sum(1), expected, atol=2e-12, rtol=0)
                covered.update(real.tolist())
                highest_probability = max(highest_probability, float(values.max()*DT_MS/1000))
                if start == 0:
                    np.savez_compressed(OUT/"handoff"/task/f"{mode}_batch_000.npz", rates_hz=values,
                        packed_rates_hz=packed.reshape(len(values), -1), classes=capsule["classes"],
                        image_indices_0=ids, repetition_ids=np.zeros(20, dtype=int),
                        dt_ms=np.array(DT_MS), mu0=np.array(1.), sigma_hz=np.array(4. if mode == "gaussian_poisson" else 0.),
                        already_physical_Hz=np.array(True), requires_additional_gain=np.array(False),
                        requires_additional_time_compensation=np.array(False))
                batches += 1
        assert len(covered) == n
        indices = np.array([0, n-1, n//2])
        repeats = np.array([0, 1, 7])
        together = bin_rates(capsule, indices, repeats, mode="gaussian_poisson")
        separately = np.concatenate([bin_rates(capsule, [i], [r], mode="gaussian_poisson") for i, r in zip(indices, repeats)])
        np.testing.assert_array_equal(together, separately)
        np.testing.assert_array_equal(together[[2, 0, 1]], bin_rates(capsule, indices[[2, 0, 1]], repeats[[2, 0, 1]], mode="gaussian_poisson"))
        assert not np.array_equal(bin_rates(capsule, indices, 0, mode="gaussian_poisson"), bin_rates(capsule, indices, 1, mode="gaussian_poisson"))
        np.testing.assert_array_equal(bin_rates(capsule, indices, 0, mode="gaussian_poisson", sigma_hz=0),
                                      bin_rates(capsule, indices, 5, mode="poisson_only"))
        silent = dict(capsule)
        silent["weighted_first_event_by_bin"] = np.zeros_like(capsule["weighted_first_event_by_bin"])
        assert not bin_rates(silent, indices, repeats, mode="gaussian_poisson").any()
        assert not bin_rates(capsule, [-1, -1], [3, 4], mode="gaussian_poisson").any()
        fixture = materialize_schedule(capsule, np.arange(20), 0, mode="poisson_only")
        wrong = WangConfig(k, batch_size=20, dt_ms=.05, duration_ms=DURATION_MS,
                           stim_on_ms=ON_MS, stim_off_ms=OFF_MS, total_neurons=k*1000)
        try:
            RateSchedule(fixture, dt_ms=DT_MS).packed(wrong)
        except ValueError:
            pass
        else:
            raise AssertionError("Mismatched native clock was accepted")
        tasks.append(dict(task=task, images=n, classes=capsule["classes"].tolist(), total_neurons=config.total_neurons,
            n_e=config.n_e, n_i=config.n_i, selective_pool_size=config.pool_size, nonselective=config.n_nonselective,
            all_images_covered=True, physical_batches_checked=batches, shape=[30000,20,k],
            packed_shape=[30000,20*(k+1)], rates_are_Hz=True, zero_nonselective_stimulus=True,
            zero_before_onset_and_after_offset=True, empty_visual_bins_remain_zero=True,
            stateless_batch_order_and_repeat_reproducibility=True, independent_repeat_rate_draws=True,
            padded_slots_zero=True, same_dose_no_second_gain_or_duration_compensation=True,
            wrong_clock_rejected=True, maximum_default_tick_probability=highest_probability,
            human_outcomes_not_in_input_capsule=True, capsule_sha256=digest(capsule_path)))
    for path, expected in hashes.items():
        assert digest(path) == expected
    handoff = OUT/"handoff"
    shutil.copy2(HERE/"input_generator.py", handoff/"input_generator.py")
    (handoff/"README_FA.txt").write_text(
        "بستهٔ ورودی نرخ برای Wang؛ بدون اجرای شبکه\n"
        "input_capsule.npz شامل تمام تصاویر همان تکلیف، ترتیب گزینه‌ها و رویدادهای وزن‌دار ثابت است؛ دادهٔ انسانی در ورودی وجود ندارد.\n"
        "دو حالت: poisson_only و gaussian_poisson. بهرهٔ پیش‌فرض mu0=1؛ sigma=4 Hz پس از اعمال بهره؛ نویز گاوسی یک بار در هر بازهٔ دیداری ۱۶٫۶/۱۶٫۷ ms نمونه می‌شود.\n"
        "نوسان نرخ درون جمعیت هر گزینه مشترک است. در مدار، هر نورون باید قطار پواسونی مستقلِ مشروط به همان نرخ را دریافت کند؛ قطار مشترک را روی کل جمعیت پخش نکنید.\n"
        "از materialize_schedule استفاده کنید و آرایهٔ [30000,20,K] را مستقیماً به RateSchedule و مسیر stimulus_rates_hz بدهید. بسته‌های batch_000 نمونهٔ آمادهٔ واقعی با نرخ و قالب packed هستند.\n"
        "نرخ‌ها از قبل Hz هستند. بهره، تقسیم بر مدت بازه و جبران قدیمی ۵۰۰/۱۰۰۰ ms را دوباره اعمال نکنید؛ از کانکتور قدیمیِ evidence-to-rate دوباره عبور نکنند.\n"
        "پارامترهای زمانی: dt=0.1 ms، duration=3000 ms، stim_on=50 ms، stim_off=550 ms. NS ورودی حسی صفر دارد.\n"
        "هندسهٔ بررسی‌شده: سه‌کلاسه N=3000 و جمعیت انتخابی 360؛ چهارکلاسه N=4000 و جمعیت انتخابی 480.\n"
        "repetition_id و ترتیب تصویر، نمونهٔ گاوسی را به‌صورت بازتولیدپذیر تعیین می‌کنند. RNG اسپایک و پس‌زمینهٔ خود مدار باید در اجرای آتی طبق سیاست تکرارهای آن تنظیم شود؛ بسته نرخ را دوباره با نویز گاوسی مخلوط نکنید.\n"
        "آمادگی تأییدشده مربوط به واحد، قالب، زمان‌بندی، آمار ورودی و اتصال داده است؛ بهینه‌بودن mu0 برای دینامیک Wang یا برازش DT/RT هنوز آزموده نشده است.\n",
        encoding="utf-8")
    result = dict(status="input_interface_ready", target_source_sha256=hashes, tasks=tasks,
        network_builds=0, network_runs=0, native_dynamics_tested=False,
        mu0_calibrated_for_Wang=False, original_controller_policies_unchanged=True,
        validator_code_sha256=digest(Path(__file__)), generator_code_sha256=digest(HERE/"input_generator.py"))
    write(handoff/"dry_run_compatibility.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
