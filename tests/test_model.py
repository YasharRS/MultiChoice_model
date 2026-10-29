"""Meaningful parity checks against the supplied v31 code and real checkpoints."""
import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
import torch
from torch import nn
from torch.nn import Parameter
from SpykeTorch import functional as sf, snn, utils

from vision.checkpoints import load_evaluation_checkpoint, state_sha256
from vision.config import TASKS
from vision.model import VisionModel, first_crossing_events
from vision.preprocessing import S1Transform, safe_latency

torch.set_num_threads(2)


def reference_class():
    path = os.environ.get("VISION_REFERENCE_NOTEBOOK")
    if not path:
        pytest.skip("Set VISION_REFERENCE_NOTEBOOK for independent source-parity checks")
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    source = next("".join(c.get("source", [])) for c in notebook["cells"]
                  if "class visionmoduleETHSELECTED(" in "".join(c.get("source", [])))
    tree = ast.parse(source)
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.ClassDef)
    namespace = dict(torch=torch, nn=nn, Parameter=Parameter, sf=sf, snn=snn)
    exec(compile(tree, "v31_reference_class", "exec"), namespace)
    return namespace["visionmoduleETHSELECTED"]


def test_events_are_not_repeated_flags():
    wave = torch.tensor([0, 0, 1, 1, 1]).reshape(5, 1)
    assert first_crossing_events(wave).flatten().tolist() == [0, 0, 1, 0, 0]
    assert first_crossing_events(torch.tensor([0, 1, 0, 1])).tolist() == [0, 1, 0, 0]


def test_first_crossings_survive_threshold_flicker_without_inventing_events():
    wave = torch.tensor([[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0]])
    events = first_crossing_events(wave)
    assert events.tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert torch.equal(events.sum(dim=0), wave.amax(dim=0))
    with pytest.raises(ValueError, match="binary"):
        first_crossing_events(torch.tensor([0., 0.5, 1.]))


def test_export_latches_flags_without_changing_raw_potentials(monkeypatch):
    model = VisionModel().eval()
    raw = torch.tensor([0., 2.0000002, 1.9999999, 2.0000002]).reshape(4, 1, 1, 1)
    wave = (raw > 2).float()
    monkeypatch.setattr(model, "_layers", lambda *_args: {3: (raw, wave, raw)})
    activity = model.extract_conv3(torch.zeros(4, 2, 1, 1))
    assert torch.equal(activity.potentials, raw)
    assert activity.cumulative.flatten().tolist() == [0, 1, 1, 1]
    assert activity.events.flatten().tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("count", [0, 1, 7, 29])
def test_empty_sparse_encoding_does_not_invent_events(count):
    x = torch.zeros(1, 2, 8, 8)
    x.flatten()[:count] = torch.arange(1, count + 1).float()
    wave = safe_latency(x)
    assert wave.shape == (30, 2, 8, 8)
    assert int(first_crossing_events(wave).sum()) == count


def test_ordinary_encoder_matches_pinned_reference():
    torch.manual_seed(2)
    x = torch.rand(1, 2, 10, 10)
    assert torch.equal(safe_latency(x), utils.Intensity2Latency(30)(x).sign().byte())


def test_gray_padding_removes_frame_without_changing_geometry():
    image = Image.new("L", (256, 256), 127)
    baseline, corrected = S1Transform(), S1Transform("gray_background")
    assert baseline.dog(image).shape == corrected.dog(image).shape == (1, 2, 262, 262)
    assert int(torch.count_nonzero(baseline.dog(image))) == 6144
    assert int(torch.count_nonzero(corrected.dog(image))) == 0
    assert not bool(corrected(image).any())


def test_model_eval_matches_original_and_training_updates_match():
    old_class = reference_class()
    torch.manual_seed(3)
    old = old_class()
    new = VisionModel()
    new.load_state_dict(old.state_dict(), strict=True)
    wave = S1Transform()(Image.fromarray(np.random.default_rng(3).integers(
        0, 256, size=(256, 256), dtype=np.uint8)))
    old.eval(); new.eval()
    with torch.no_grad():
        expected = old(wave, 3)
        actual = new(wave, 3)
        exported = new.extract_conv3(wave)
    assert exported.potentials.shape == (30, 400, 15, 15)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(exported.summaries()["temporal_potentials"], actual, rtol=0, atol=0)
    assert torch.equal(exported.events.sum(dim=0), exported.cumulative[-1])
    for layer in (1, 2, 3):
        old.train(); new.train()
        # Exercise the numerical learning-rate growth boundary as well as STDP.
        setattr(old, f"spk_cnt{layer}", 499)
        setattr(new, f"spk_cnt{layer}", 499)
        old(wave, layer); new(wave, layer)
        assert old.ctx["winners"] == new.ctx["winners"]
        old.stdp(layer); new.stdp(layer)
        for key, value in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("task", ["3class", "4class"])
def test_real_task_checkpoints_are_unchanged_and_match_reference(task):
    root = os.environ.get("VISION_TEST_WEIGHTS_ROOT")
    if not root:
        pytest.skip("Set VISION_TEST_WEIGHTS_ROOT for real checkpoint tests")
    old = reference_class()()
    model = VisionModel()
    info = load_evaluation_checkpoint(model, TASKS[task], root)
    old.load_state_dict(model.state_dict()); old.eval()
    before = state_sha256(model)
    generator = np.random.default_rng(10)
    image = Image.fromarray(generator.integers(0, 256, (256, 256), dtype=np.uint8))
    wave = S1Transform()(image)
    with torch.no_grad():
        activity = model.extract_conv3(wave)
        torch.testing.assert_close(activity.summaries()["temporal_potentials"], old(wave, 3), rtol=0, atol=0)
    assert info["task_id"] == task
    assert state_sha256(model) == before


def test_cross_task_provenance_is_rejected(tmp_path):
    from dataclasses import replace
    source = tmp_path / "saved_l3_robust.net"
    source.write_bytes(b"not_needed_if_marker_rejected")
    source.with_suffix(".complete.json").write_text(json.dumps(dict(
        dataset_mode="4class", completed=True, layer_idx=3, weight_file=source.name)))
    spec = replace(TASKS["3class"], checkpoint_relative=source.name)
    with pytest.raises(ValueError, match="task/completion/layer"):
        load_evaluation_checkpoint(VisionModel(), spec, tmp_path)
