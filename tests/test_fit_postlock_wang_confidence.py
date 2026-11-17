from copy import deepcopy
import json

import numpy as np
import pytest

from tools import fit_postlock_wang_confidence as fit
from behavioral.research.pooled_protocol import NOISES, sha


def banks(k):
    task = f"{k}class"
    source_sets = {True: [], False: []}
    records = {True: ([], []), False: ([], [])}
    parameters = {"w_plus": 1.7}
    index = 0
    for label in range(k):
        for j in range(7):
            is_train = j < 6
            sources = source_sets[is_train]
            human, native = records[is_train]
            source = f"{label}:source:{j}"
            sources.append(source)
            for n, noise in enumerate(NOISES):
                gap = float(1 + label + (4 - n) * .65 + j * .15)
                confidence = float(100 / (1 + np.exp(-(-.3 + .7 * np.log1p(gap)))))
                for person in range(20):
                    human.append(dict(task=task, trial_id=f"{index}:{person}", subject_id=f"p{person}",
                                      source_id=source, vision_sample_index=index, noise_level=noise,
                                      true_label_vision=label, confidence_0_100=confidence, valid_C=True))
                native.append(dict(task=task, source_id=source, index=index, noise_level=noise, label=label,
                                   repeat=0, choice=label, tie=False, timeout=False, gap_hz=gap, L_s=.25,
                                   threshold_hz=20., parameters=parameters))
                index += 1
    return source_sets, records, dict(schema=fit.CHOICE_SCHEMA, task=task, status="train_wang_choice_locked",
                                      objective="accuracy_and_DT", confidence_used_in_selection=False,
                                      parameters=parameters, threshold_hz=20.)


def lock_inputs(tmp_path, k, *, update_train=None):
    sources, records, choice_lock = banks(k)
    human, native = records[True]
    if update_train is not None:
        update_train(human, native)
    choice_lock.update(split=dict(train_sources=sources[True], held_sources=sources[False]),
                       train_native_sha256=fit.native_signature(native))
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps(choice_lock), encoding="utf-8")
    kwargs = dict(task=choice_lock["task"], **choice_lock["split"], train_human=human, train_native=native,
                  choice_lock_path=choice, output=tmp_path / "confidence_lock.json")
    return sources, records, kwargs


@pytest.mark.parametrize("k", [3, 4])
def test_choose_train_then_apply_same_gap_map_on_original_held_images(tmp_path, monkeypatch, k):
    sources, records, kwargs = lock_inputs(tmp_path, k)
    held_human, held_native = records[False]
    choice = json.loads(kwargs["choice_lock_path"].read_text(encoding="utf-8"))
    choice["held_native_sha256"] = fit.native_signature(held_native)
    kwargs["choice_lock_path"].write_text(json.dumps(choice), encoding="utf-8")
    confidence = fit.select_and_lock(**kwargs)
    original = deepcopy(held_native)
    assert confidence["status"] == "confidence_locked"
    assert confidence["held_outcomes_read"] is False
    assert set(confidence["inner_source_folds"]) == set(sources[True])
    assert set(confidence["inner_source_folds"]).isdisjoint(sources[False])
    assert set(confidence["candidates"]) == {"parametric", "histogram"}
    assert confidence["selected_family"] == min(fit.KINDS, key=lambda k: confidence["candidates"][k]["inner_mean_mae"])
    assert len(confidence["candidates"]["histogram"]["folds"]) == 3
    with pytest.raises(FileExistsError):
        fit.select_and_lock(**kwargs)

    def fail(*args, **kwargs):
        pytest.fail("Held evaluation must never fit another map")

    monkeypatch.setattr(fit, "_fit_family", fail)
    score = fit.score_held(confidence_lock_path=kwargs["output"], expected_lock_sha256=sha(kwargs["output"]),
                          held_human=held_human, held_native=held_native, expected_held_native_sha256=fit.native_signature(held_native),
                          output=tmp_path / "held.json")
    assert score["status"] == "held_scored"
    assert score["map_family"] == confidence["selected_family"]
    assert len(score["summary"]["cells"]) == k * 5
    assert score["summary"]["confidence_mean_mae"] < 3
    assert score["summary"]["native_paths_without_confidence"] == 0
    assert len(score["summary"]["images"]) == k * 5
    assert all(image["unique_native_decisions"] == 1 for image in score["summary"]["images"])
    assert held_native == original
    another_bank = deepcopy(held_native)
    another_bank[0]["gap_hz"] += 1
    with pytest.raises(ValueError, match="locked choice bank"):
        fit.score_held(confidence_lock_path=kwargs["output"], expected_lock_sha256=sha(kwargs["output"]),
                       held_human=held_human, held_native=another_bank,
                       expected_held_native_sha256=fit.native_signature(another_bank),
                       output=tmp_path / "wrong-bank.json")


def test_source_descendant_and_native_bank_leakage_refused(tmp_path):
    _, records, kwargs = lock_inputs(tmp_path, 3)
    kwargs["train_human"] = kwargs["train_human"] + records[False][0][:20]
    with pytest.raises(ValueError, match="Wrong human split"):
        fit.select_and_lock(**kwargs)
    kwargs["train_human"] = kwargs["train_human"][:-40]
    with pytest.raises(ValueError, match="all five noise descendants"):
        fit.select_and_lock(**kwargs)
    kwargs["train_human"] += records[True][0][-20:]
    kwargs["train_native"] = deepcopy(kwargs["train_native"])
    kwargs["train_native"][0]["gap_hz"] += 1
    with pytest.raises(ValueError, match="locked choice bank"):
        fit.select_and_lock(**kwargs)


def test_ties_timeouts_never_create_confidence_or_complete_a_missing_cell(tmp_path):
    _, records, kwargs = lock_inputs(tmp_path, 3)
    fit.select_and_lock(**kwargs)
    held_human, held_native = records[False]
    held_native[0].update(choice=-1, timeout=True, L_s=None, gap_hz=None)
    held_native[1].update(choice=-1, tie=True, gap_hz=None)
    score_args = dict(confidence_lock_path=kwargs["output"], expected_lock_sha256=sha(kwargs["output"]),
                      held_human=held_human, held_native=held_native,
                      expected_held_native_sha256=fit.native_signature(held_native), output=tmp_path / "held.json")
    result = fit.score_held(**score_args)
    assert result["status"] == "incomplete_held_confidence_cell_coverage"
    assert result["summary"]["confidence_mean_mae"] is None
    assert result["summary"]["native_paths_without_confidence"] == 2
    assert sum(image["model_mean"] is None for image in result["summary"]["images"]) == 2
    assert all(cell["model_mean"] is None and cell["human_mean"] is not None
               for cell in result["summary"]["cells"] if cell["unique_native_decisions"] == 0)
    with pytest.raises(ValueError, match="verified bank"):
        fit.score_held(**dict(score_args, expected_held_native_sha256="0" * 64))
    with pytest.raises(ValueError, match="Lock SHA256"):
        fit.score_held(**dict(score_args, expected_lock_sha256="0" * 64))
    with pytest.raises(ValueError, match="complete actually measured"):
        fit.score_held(**dict(score_args, held_native=held_native[:-1],
                              expected_held_native_sha256=fit.native_signature(held_native[:-1])))
