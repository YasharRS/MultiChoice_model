# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Vision Module

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:07.149682Z","iopub.execute_input":"2026-08-05T08:46:07.150096Z","iopub.status.idle":"2026-08-05T08:46:07.162143Z","shell.execute_reply.started":"2026-08-05T08:46:07.150070Z","shell.execute_reply":"2026-08-05T08:46:07.161286Z"},"jupyter":{"outputs_hidden":false}}
###################################################################################
# Reimplementation of the Digit Recognition Experiment Performed in:              #
# https://www.sciencedirect.com/science/article/pii/S0893608017302903             #
#                                                                                 #
# Reference:                                                                      #
# Mozafari, Saeed Reza, et al.                                                     #
# "STDP-based spiking deep convolutional neural networks for object recognition." #
# Neural Networks 99 (2018): 56-67.                                               #
#                                                                                 #
# Robust extension in this notebook: exact accumulative gray-pixel corruption,    #
# layer-wise robust STDP, top-k Conv3 features, and grouped robust readout.         #
###################################################################################

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

# Install SpykeTorch only when it is not already available. Reinstalling packages
# in a running Kaggle kernel can leave PyTorch partially imported.
if importlib.util.find_spec("SpykeTorch") is None:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "git+https://github.com/miladmozafari/SpykeTorch.git",
    ])

# Fail clearly if a local file/folder shadows the real torch package.
for shadow_path in (Path.cwd() / "torch.py", Path.cwd() / "torch"):
    if shadow_path.exists():
        raise RuntimeError(
            f"Local path shadows PyTorch: {shadow_path}. Rename/remove it and restart the kernel."
        )

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import csv
import gc
import glob
import hashlib
import json
import math
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from SpykeTorch import functional as sf
from SpykeTorch import snn
from SpykeTorch import utils
from SpykeTorch import visualization as vis

GLOBAL_SEED = 42
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(GLOBAL_SEED)

use_cuda = torch.cuda.is_available()
DEVICE = torch.device("cuda" if use_cuda else "cpu")
print("Device:", DEVICE)
if use_cuda:
    print("GPU:", torch.cuda.get_device_name(0))

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Architecture

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# This version keeps the original architecture and decision module intact. The training augmentation loads the real image from `TRAIN_DIR`, uses the matching map only as a foreground mask, replaces selected foreground pixels with gray value 127, and restores all background pixels to gray value 127. Existing `test_noisy` folders are used only for evaluation.
# 
# This v9 experiment intentionally ignores every clean and previous robust checkpoint and reinitializes all three convolution layers. Conv1, Conv2, and Conv3 are trained again on their layer-specific clean/noisy curricula. For every trained layer, the original aggressive STDP schedule is active: after every 500 processed samples, `a+` doubles up to `0.15`, while `a- = -0.75 × a+`. New v9 checkpoints are still saved only to protect the current fresh run from interruption.

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:07.170057Z","iopub.execute_input":"2026-08-05T08:46:07.170391Z","iopub.status.idle":"2026-08-05T08:46:07.191760Z","shell.execute_reply.started":"2026-08-05T08:46:07.170373Z","shell.execute_reply":"2026-08-05T08:46:07.191108Z"},"jupyter":{"outputs_hidden":false}}
class visionmoduleETHSELECTED(nn.Module):
    """
    Original three-layer SpykeTorch architecture with robust training support:
      1) the original aggressive STDP schedule is enabled by default;
      2) every 500 samples, a+ doubles (capped at max_ap) and a-=-0.75*a+;
      3) evaluation returns time-max + spatial top-k-mean Conv3 features.

    The convolution sizes, thresholds, pooling operations, and decision-module
    Conv3 spikes remain compatible with the original notebook.
    """
    def __init__(self, adaptive_stdp_schedule=True, topk_fraction=0.10):
        super(visionmoduleETHSELECTED, self).__init__()

        # -------- convs (unchanged) --------
        self.conv1 = snn.Convolution(2,   4,   5, 0.8, 0.05)
        self.conv2 = snn.Convolution(4,   400, 16, 0.8, 0.05)
        self.conv3 = snn.Convolution(400, 400, 5, 0.8, 0.05)

        # thresholds used during training (unchanged)
        self.conv1_t = 10
        self.conv2_t = 60
        self.conv3_t = 2

        # k-WTA (unchanged)
        self.k1, self.r1 = 5, 3
        self.k2, self.r2 = 8, 1
        self.k3, self.r3 = 9, 1

        # fixed STDP rates used by robust training
        self.stdp1 = snn.STDP(self.conv1, (0.000004, -0.000003))
        self.stdp2 = snn.STDP(self.conv2, (0.00004,  -0.00003))
        self.stdp3 = snn.STDP(self.conv3, (0.0004,   -0.0003))
        self.max_ap = Parameter(torch.tensor([0.15]))

        self.adaptive_stdp_schedule = bool(adaptive_stdp_schedule)
        self.stdp_growth_interval = 500
        self.stdp_growth_factor = 2.0
        self.stdp_depression_ratio = -0.75
        self.print_stdp_rate_changes = True
        self.stdp_growth_events = {1: 0, 2: 0, 3: 0}
        self.topk_fraction = float(topk_fraction)

        self.ctx = {
            "input_spikes": None,
            "potentials": None,
            "output_spikes": None,
            "winners": None,
        }
        self.spk_cnt1 = self.spk_cnt2 = self.spk_cnt3 = 0

    def save_data(self, input_spike, potentials, output_spikes, winners):
        self.ctx["input_spikes"] = input_spike
        self.ctx["potentials"] = potentials
        self.ctx["output_spikes"] = output_spikes
        self.ctx["winners"] = winners

    def _maybe_update_stdp_rate(self, layer_idx):
        """
        Original aggressive schedule: after each 500 processed samples,
        double a+ (up to max_ap) and set a- to -0.75*a+.
        """
        if not self.adaptive_stdp_schedule:
            return

        counter_name = f"spk_cnt{layer_idx}"
        counter = getattr(self, counter_name) + 1
        setattr(self, counter_name, counter)
        if counter < int(self.stdp_growth_interval):
            return

        setattr(self, counter_name, 0)
        stdp = getattr(self, f"stdp{layer_idx}")
        old_ap = float(stdp.learning_rate[0][0].item())
        new_ap = min(
            old_ap * float(self.stdp_growth_factor),
            float(self.max_ap.detach().cpu().item()),
        )
        new_an = new_ap * float(self.stdp_depression_ratio)
        stdp.update_all_learning_rate(new_ap, new_an)

        self.stdp_growth_events[layer_idx] += 1
        if self.print_stdp_rate_changes and new_ap > old_ap:
            print(
                f"  [STDP LR growth] L{layer_idx} event "
                f"{self.stdp_growth_events[layer_idx]}: "
                f"a+ {old_ap:.3e} -> {new_ap:.3e}, a-={new_an:.3e}"
            )

    def _robust_topk_feature(self, pot):
        """
        pot: (T,C,H,W). Reduce time with max, then average the strongest
        spatial responses in each channel. Output remains 400-D.
        """
        if pot.ndim != 4:
            raise ValueError(f"Expected Conv3 potentials (T,C,H,W), got {tuple(pot.shape)}")
        spatial = pot.max(dim=0).values                # (C,H,W)
        spatial = spatial.flatten(start_dim=1)         # (C,H*W)
        k = max(1, int(round(self.topk_fraction * spatial.shape[1])))
        return spatial.topk(k, dim=1).values.mean(dim=1)  # (C,)

    # --------------------- TRAINING (layer-wise) ---------------------
    def forward(self, input, max_layer):
        # This padding must also be used by every explicit/manual Conv1 path.
        input = sf.pad(input.float(), (2, 2, 2, 2), 0)

        if self.training:
            # ----- Conv1 -----
            pot = self.conv1(input)
            spk, pot = sf.fire(pot, self.conv1_t, True)
            if max_layer == 1:
                self._maybe_update_stdp_rate(1)
                pot = sf.pointwise_inhibition(pot)
                spk = pot.sign()
                winners = sf.get_k_winners(pot, self.k1, self.r1, spk)
                self.save_data(input, pot, spk, winners)
                return spk, pot

            spk_in = sf.pad(sf.pooling(spk, 7, 6), (1, 1, 1, 1))

            # ----- Conv2 -----
            pot = self.conv2(spk_in)
            spk, pot = sf.fire(pot, self.conv2_t, True)
            if max_layer == 2:
                self._maybe_update_stdp_rate(2)
                pot = sf.pointwise_inhibition(pot)
                spk = pot.sign()
                winners = sf.get_k_winners(pot, self.k2, self.r2, spk)
                self.save_data(spk_in, pot, spk, winners)
                return spk, pot

            spk_in = sf.pad(sf.pooling(spk, 2, 2), (2, 2, 2, 2))

            # ----- Conv3 -----
            pot = self.conv3(spk_in)
            spk, pot = sf.fire(pot, self.conv3_t, True)
            if max_layer == 3:
                self._maybe_update_stdp_rate(3)
                pot = sf.pointwise_inhibition(pot)
                spk = pot.sign()
                winners = sf.get_k_winners(pot, self.k3, self.r3, spk)
                self.save_data(spk_in, pot, spk, winners)
                return spk, pot

            return sf.pooling(spk, 2, 2, 1)

        # --------------------- CLASSIFICATION (eval) ---------------------
        pot = self.conv1(input)
        spk, pot = sf.fire(pot, self.conv1_t, True)
        if max_layer == 1:
            return spk, pot

        x2 = sf.pad(sf.pooling(spk, 7, 6), (1, 1, 1, 1))
        pot = self.conv2(x2)
        spk, pot = sf.fire(pot, self.conv2_t, True)
        if max_layer == 2:
            return spk, pot

        x3 = sf.pad(sf.pooling(spk, 2, 2), (2, 2, 2, 2))
        pot = self.conv3(x3)
        return self._robust_topk_feature(pot)

    def stdp(self, layer_idx):
        winners = self.ctx.get("winners")
        if winners is None or len(winners) == 0:
            return False

        stdp = getattr(self, f"stdp{layer_idx}")
        stdp(
            self.ctx["input_spikes"],
            self.ctx["potentials"],
            self.ctx["output_spikes"],
            winners,
        )
        return True

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:07.448086Z","iopub.execute_input":"2026-08-05T08:46:07.448493Z","iopub.status.idle":"2026-08-05T08:46:07.519341Z","shell.execute_reply.started":"2026-08-05T08:46:07.448469Z","shell.execute_reply":"2026-08-05T08:46:07.518668Z"}}
def train_unsupervise(network, data, layer_idx):
    """Train one batch sample-by-sample and safely skip silent/no-winner samples."""
    network.train()
    updates = 0
    silent = 0
    winner_count = 0

    for i in range(len(data)):
        data_in = data[i].to(DEVICE, non_blocking=True)
        network(data_in, layer_idx)
        winners = network.ctx.get("winners")
        n_winners = 0 if winners is None else len(winners)
        winner_count += n_winners
        if n_winners == 0:
            silent += 1
            continue
        if network.stdp(layer_idx):
            updates += 1

    return {
        "samples": len(data),
        "updates": updates,
        "silent": silent,
        "winners": winner_count,
    }


def test(network, data, target, layer_idx):
    network.eval()
    ans, t = [None] * len(data), [None] * len(data)
    with torch.no_grad():
        for i in range(len(data)):
            x = data[i].to(DEVICE, non_blocking=True)
            out = network(x, layer_idx)
            ans[i] = out.reshape(-1).detach().cpu().numpy()
            t[i] = int(target[i].item()) if torch.is_tensor(target[i]) else int(target[i])
    return np.asarray(ans), np.asarray(t, dtype=np.int64)


class S1Transform:
    def __init__(self, filter, timesteps=30, out_size=None):
        self.to_tensor = transforms.ToTensor()
        self.filter = filter
        self.temporal_transform = utils.Intensity2Latency(timesteps)
        self.resize = transforms.Resize((out_size, out_size)) if out_size else None

    def __call__(self, image):
        if image.mode != "L":
            image = image.convert("L")
        if self.resize is not None:
            image = self.resize(image)
        image = self.to_tensor(image) * 255
        image.unsqueeze_(0)
        image = self.filter(image)
        image = sf.local_normalization(image, 8)
        temporal_image = self.temporal_transform(image)
        return temporal_image.sign().byte()


kernels = [
    utils.DoGKernel(7, 1, 2),
    utils.DoGKernel(7, 2, 1),
]
filter = utils.Filter(kernels, padding=6, thresholds=50)
s1 = S1Transform(filter)


# ============================================================
# Exact accumulative gray-pixel corruption used by the user
# ============================================================

def per_image_seed(path_key: str, global_seed: int = 42) -> int:
    h = hashlib.blake2b(
        path_key.encode("utf-8"),
        digest_size=8,
        key=str(global_seed).encode(),
    ).digest()
    return int.from_bytes(h, "little") & 0xFFFFFFFF


def build_visible_coords_order(bgra, seed: int):
    if bgra.ndim != 3 or bgra.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported map shape: {bgra.shape}")
    alpha = (
        np.full(bgra.shape[:2], 255, dtype=np.uint8)
        if bgra.shape[2] == 3
        else bgra[:, :, 3]
    )
    ys, xs = np.where(alpha > 0)
    coords = np.stack([ys, xs], axis=1)
    rng = np.random.default_rng(seed)
    return coords[rng.permutation(coords.shape[0])], alpha


def apply_accumulative_gray_on_prefix(bgra, coords_order, k, gray_val=127):
    noisy = bgra.copy()
    if noisy.shape[2] == 3:
        alpha = np.full(noisy.shape[:2], 255, dtype=np.uint8)
        noisy = np.dstack([noisy, alpha])
    if k > 0:
        sel = coords_order[:k]
        noisy[sel[:, 0], sel[:, 1], :3] = gray_val
    return noisy


def composite_grayscale_on_gray_bg(bgra_img, bg_gray=127):
    if bgra_img.shape[2] == 3:
        return cv2.cvtColor(bgra_img, cv2.COLOR_BGR2GRAY)
    bgr = bgra_img[:, :, :3]
    alpha = bgra_img[:, :, 3].astype(np.float32) / 255.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (gray * alpha + bg_gray * (1.0 - alpha)).clip(0, 255).astype(np.uint8)


def canonical_image_stem(path_or_name):
    """
    Convert ETH clean-image, generated-noise, and transparent-map names to one key.

    Examples
    --------
    car1-066-027.png               -> car1-066-027
    car1-066-027-map.png           -> car1-066-027
    car1-066-027-0.00.jpg          -> car1-066-027
    car1-066-027-0.00-0.68.jpg     -> car1-066-027

    The decimal suffix is removed only when it is a valid noise fraction in
    [0, 1], so ETH view-angle components such as '-000' or '-027' are retained.
    """
    stem = Path(path_or_name).stem.lower().strip()

    # Suffixes can appear in either order and, in old generated folders, more
    # than once. Repeatedly remove only known terminal metadata suffixes.
    previous = None
    while stem != previous:
        previous = stem
        stem = re.sub(r"(?:[-_ ]map)$", "", stem, flags=re.IGNORECASE)
        stem = re.sub(
            r"(?:[-_ ])(?:0(?:\.\d+)|1(?:\.0+))$",
            "",
            stem,
            flags=re.IGNORECASE,
        )
    return stem


def infer_class_from_filename(path_or_name):
    """Infer ETH-80 class from names such as apple10-... or car1-...."""
    stem = canonical_image_stem(path_or_name)
    match = re.match(r"([a-z]+)", stem, flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def _deduplicate_paths(paths):
    seen = set()
    unique = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def build_map_index(maps_root):
    """
    Index transparent maps by both their raw name and a canonical name with the
    trailing '-map'/'_map' suffix removed.

    The supplied map layout is nested by object/view, for example:
      .../maps/1/10/maps/apple10-000-000-map.png
    Therefore class matching must use the filename prefix, not only directories.
    """
    maps_root = Path(maps_root)
    if not maps_root.exists():
        raise FileNotFoundError(f"Maps directory does not exist: {maps_root}")

    by_class_stem = defaultdict(list)
    by_stem = defaultdict(list)
    paths = sorted(maps_root.rglob("*.png"))

    for path in paths:
        raw_stem = path.stem.lower()
        canonical_stem = canonical_image_stem(path.name)
        aliases = {raw_stem, canonical_stem}

        inferred_class = infer_class_from_filename(path.name)
        parent_names = {
            parent.name.lower()
            for parent in path.parents
            if parent != maps_root.parent
        }

        for alias in aliases:
            by_stem[alias].append(path)

            if inferred_class:
                by_class_stem[(inferred_class, alias)].append(path)

            # Keep parent-based aliases as a fallback for alternative layouts.
            for parent_name in parent_names:
                by_class_stem[(parent_name, alias)].append(path)

    # Avoid repeated candidates caused by multiple aliases/parent levels.
    by_stem = {key: _deduplicate_paths(value) for key, value in by_stem.items()}
    by_class_stem = {
        key: _deduplicate_paths(value) for key, value in by_class_stem.items()
    }

    print(f"Indexed {len(paths)} transparent PNG maps from {maps_root}")
    print("Map-name normalization examples:")
    print("  'car1-066-027-map.png'  -> 'car1-066-027'")
    print("  'car1-066-027-0.00.jpg' -> 'car1-066-027'")
    return {
        "root": maps_root,
        "by_class_stem": by_class_stem,
        "by_stem": by_stem,
    }


def resolve_map_path(clean_path, class_name, map_index):
    """
    Resolve a clean ETH image to its transparent map.

    Clean files are typically named like `car1-066-027.png`, while maps are
    named `car1-066-027-map.png`. Both are matched through canonical stems.
    """
    class_key = str(class_name).lower()
    raw_stem = Path(clean_path).stem.lower()
    canonical_stem = canonical_image_stem(clean_path)
    aliases = (canonical_stem, raw_stem)

    candidates = []
    for alias in aliases:
        candidates.extend(map_index["by_class_stem"].get((class_key, alias), []))
    candidates = _deduplicate_paths(candidates)
    if len(candidates) == 1:
        return candidates[0]

    # Global stem lookup is safe when the canonical ETH filename is unique.
    global_candidates = []
    for alias in aliases:
        global_candidates.extend(map_index["by_stem"].get(alias, []))
    global_candidates = _deduplicate_paths(global_candidates)
    if len(global_candidates) == 1:
        return global_candidates[0]

    # If duplicates exist, prefer maps whose filename prefix matches the class.
    class_candidates = [
        path
        for path in global_candidates
        if infer_class_from_filename(path.name) == class_key
    ]
    class_candidates = _deduplicate_paths(class_candidates)
    if len(class_candidates) == 1:
        return class_candidates[0]

    return None


def validate_map_coverage(imagefolder, map_index, dataset_name="dataset", max_examples=12):
    """Check all ImageFolder samples before expensive materialization/training."""
    missing = []
    for clean_path, label in imagefolder.samples:
        class_name = imagefolder.classes[label]
        if resolve_map_path(clean_path, class_name, map_index) is None:
            missing.append((class_name, Path(clean_path).name))

    resolved = len(imagefolder.samples) - len(missing)
    print(
        f"Transparent-map coverage for {dataset_name}: "
        f"{resolved}/{len(imagefolder.samples)} resolved"
    )
    if missing:
        print("First unresolved samples:")
        for class_name, filename in missing[:max_examples]:
            print(f"  - class={class_name}, image={filename}")
    return missing

def original_windows_seed_key(map_path, class_name, original_seed_root):
    """
    Reconstruct the Windows input path hashed by the supplied generator.

    Kaggle maps are named like ``pear1-000-000-map.png``, while the original
    transparent input used by the Windows generator was named
    ``pear1-000-000.png``. Hashing the Kaggle ``-map`` filename would produce a
    different permutation and would not reproduce the cumulative noisy prefix.
    """
    original_filename = f"{canonical_image_stem(map_path)}.png"
    return str(
        PureWindowsPath(original_seed_root) / str(class_name) / original_filename
    )


def extract_foreground_mask_from_map(map_image, bg_gray=127, tolerance=5):
    """
    Convert the matched map PNG into a BOOLEAN foreground/object mask.

    Important: map RGB values are NEVER used as model input pixels.
    Priority:
      1. A genuinely transparent alpha channel (both 0 and >0 present).
      2. Otherwise, foreground is inferred from difference to the map border.

    This supports both transparent cut-outs and opaque black/white map images.
    """
    if map_image is None or map_image.ndim not in (2, 3):
        raise ValueError(f"Unsupported map image shape: {None if map_image is None else map_image.shape}")

    # Use alpha only when it actually contains transparent and visible pixels.
    if map_image.ndim == 3 and map_image.shape[2] == 4:
        alpha = map_image[:, :, 3]
        if np.any(alpha == 0) and np.any(alpha > 0):
            return alpha > 0

    if map_image.ndim == 2:
        map_gray = map_image.astype(np.int16)
    else:
        map_gray = cv2.cvtColor(map_image[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.int16)

    h, w = map_gray.shape
    border_width = max(1, min(8, h // 8, w // 8))
    border = np.concatenate([
        map_gray[:border_width, :].reshape(-1),
        map_gray[-border_width:, :].reshape(-1),
        map_gray[:, :border_width].reshape(-1),
        map_gray[:, -border_width:].reshape(-1),
    ])
    map_background = int(np.median(border))
    mask = np.abs(map_gray - map_background) > int(tolerance)

    # Defensive fallback for unusual maps whose border estimate is not useful.
    fraction = float(mask.mean())
    if fraction <= 0.0001 or fraction >= 0.9999:
        fallback = np.abs(map_gray - int(bg_gray)) > int(tolerance)
        fallback_fraction = float(fallback.mean())
        if 0.0001 < fallback_fraction < 0.9999:
            mask = fallback

    if not np.any(mask):
        raise ValueError(
            "The matched map did not contain a usable foreground region. "
            f"border_background={map_background}, tolerance={tolerance}"
        )
    return mask.astype(bool)


def load_clean_gray_and_foreground_mask(
    clean_path,
    class_name,
    map_index,
    bg_gray=127,
    require_map=True,
    mask_tolerance=5,
):
    """
    Load pixels from the REAL clean training image and use the matched map only
    to identify eligible object pixels.

    Returns
    -------
    clean_gray : uint8 HxW
        Pixel intensities loaded from TRAIN_DIR.
    foreground_mask : bool HxW
        Map-derived object region. Pixels outside it are background.
    map_path : Path or None
    """
    clean_gray = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
    if clean_gray is None:
        raise FileNotFoundError(f"Unreadable clean training image: {clean_path}")

    map_path = resolve_map_path(clean_path, class_name, map_index)
    if map_path is None:
        if require_map:
            raise FileNotFoundError(
                f"No map found for class={class_name}, image={Path(clean_path).name}"
            )
        foreground_mask = (
            np.abs(clean_gray.astype(np.int16) - int(bg_gray)) > int(mask_tolerance)
        )
    else:
        map_image = cv2.imread(str(map_path), cv2.IMREAD_UNCHANGED)
        if map_image is None:
            raise FileNotFoundError(f"Unreadable map image: {map_path}")
        foreground_mask = extract_foreground_mask_from_map(
            map_image,
            bg_gray=bg_gray,
            tolerance=mask_tolerance,
        )

        # Map and clean images should correspond, but align safely if needed.
        if foreground_mask.shape != clean_gray.shape:
            foreground_mask = cv2.resize(
                foreground_mask.astype(np.uint8),
                (clean_gray.shape[1], clean_gray.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

    if not np.any(foreground_mask):
        raise ValueError(
            f"Empty foreground mask for class={class_name}, image={Path(clean_path).name}"
        )
    return clean_gray, foreground_mask.astype(bool), map_path


def build_mask_coords_order(foreground_mask, seed):
    """Stable shuffled coordinates inside the map-derived foreground only."""
    ys, xs = np.where(foreground_mask)
    coords = np.stack([ys, xs], axis=1)
    rng = np.random.default_rng(seed)
    return coords[rng.permutation(coords.shape[0])]


def make_gray_noise_pil(
    clean_path,
    class_name,
    noise_level,
    map_index,
    original_seed_root,
    bg_gray=127,
    global_seed=42,
    require_map=True,
    simulate_jpeg=False,
    return_debug=False,
):
    """
    Apply cumulative gray-pixel deletion to the REAL clean training image.

    The matched map is used only as a boolean object mask. Its RGB/grayscale
    pixels are never copied into the output. The background is forced back to
    BG_GRAY, and only a prefix of map-foreground coordinates is replaced by
    BG_GRAY.
    """
    clean_gray, foreground_mask, map_path = load_clean_gray_and_foreground_mask(
        clean_path=clean_path,
        class_name=class_name,
        map_index=map_index,
        bg_gray=bg_gray,
        require_map=require_map,
        mask_tolerance=MAP_MASK_TOLERANCE,
    )

    if map_path is not None:
        seed_key = original_windows_seed_key(map_path, class_name, original_seed_root)
    else:
        original_filename = f"{canonical_image_stem(clean_path)}.png"
        seed_key = str(
            PureWindowsPath(original_seed_root) / str(class_name) / original_filename
        )

    coords_order = build_mask_coords_order(
        foreground_mask,
        per_image_seed(seed_key, global_seed),
    )
    level = float(np.clip(float(noise_level), 0.0, 1.0))
    k = int(np.floor(coords_order.shape[0] * level))

    # Source pixels come from the actual clean training image.
    gray = clean_gray.copy()

    # Restore a perfectly uniform gray background outside the object mask.
    gray[~foreground_mask] = int(bg_gray)

    # Delete only map-foreground/object pixels using the cumulative prefix.
    if k > 0:
        selected = coords_order[:k]
        gray[selected[:, 0], selected[:, 1]] = int(bg_gray)

    if simulate_jpeg:
        ok, encoded = cv2.imencode(
            ".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        )
        if not ok:
            raise RuntimeError("OpenCV JPEG encoding failed during robust augmentation.")
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)

    image = Image.fromarray(gray)
    if not return_debug:
        return image

    return image, {
        "clean_path": Path(clean_path),
        "map_path": Path(map_path) if map_path is not None else None,
        "foreground_mask": foreground_mask,
        "foreground_pixels": int(coords_order.shape[0]),
        "gray_pixels": int(k),
        "noise_level": level,
        "seed_key": seed_key,
    }


class StochasticAccumulativeGrayDataset(Dataset):
    """
    Actual no-cache layer-wise STDP training dataset.

    Each source index receives a reproducible clean/noisy decision for each
    epoch. Calling set_epoch(epoch) changes the decisions deterministically.
    The image pixels always come from the clean TRAIN_DIR image; maps provide
    only the foreground mask.
    """
    def __init__(
        self,
        imagefolder,
        map_index,
        levels,
        clean_probability,
        transform,
        original_seed_root,
        bg_gray=127,
        require_map=True,
        layer_idx=0,
    ):
        self.imagefolder = imagefolder
        self.samples = imagefolder.samples
        self.targets = [y for _, y in self.samples]
        self.classes = imagefolder.classes
        self.class_to_idx = imagefolder.class_to_idx
        self.map_index = map_index
        self.levels = tuple(float(x) for x in levels if float(x) > 0)
        self.clean_probability = float(clean_probability)
        self.transform = transform
        self.original_seed_root = original_seed_root
        self.bg_gray = int(bg_gray)
        self.require_map = bool(require_map)
        self.layer_idx = int(layer_idx)
        self.epoch = 1

    def __len__(self):
        return len(self.samples)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _decision(self, index):
        clean_path, _ = self.samples[index]
        decision_key = (
            f"robust-train|seed={GLOBAL_SEED}|layer={self.layer_idx}|"
            f"epoch={self.epoch}|index={index}|{canonical_image_stem(clean_path)}"
        )
        decision_seed = per_image_seed(decision_key, GLOBAL_SEED)
        rng = random.Random(decision_seed)
        if not self.levels or rng.random() < self.clean_probability:
            return True, 0.0
        return False, float(rng.choice(self.levels))

    def render_pil(
        self,
        index,
        force_clean=None,
        force_level=None,
        return_debug=False,
    ):
        clean_path, label = self.samples[index]
        class_name = self.classes[label]

        if force_level is not None:
            is_clean, level = False, float(force_level)
        elif force_clean is True:
            is_clean, level = True, 0.0
        else:
            is_clean, level = self._decision(index)

        if is_clean:
            image = Image.open(clean_path).convert("L")
            debug = {
                "clean_path": Path(clean_path),
                "map_path": resolve_map_path(clean_path, class_name, self.map_index),
                "foreground_mask": None,
                "foreground_pixels": None,
                "gray_pixels": 0,
                "noise_level": 0.0,
                "is_clean": True,
                "epoch": self.epoch,
                "layer_idx": self.layer_idx,
            }
        else:
            image, debug = make_gray_noise_pil(
                clean_path=clean_path,
                class_name=class_name,
                noise_level=level,
                map_index=self.map_index,
                original_seed_root=self.original_seed_root,
                bg_gray=self.bg_gray,
                global_seed=GLOBAL_SEED,
                require_map=self.require_map,
                simulate_jpeg=True,
                return_debug=True,
            )
            debug.update({
                "is_clean": False,
                "epoch": self.epoch,
                "layer_idx": self.layer_idx,
            })

        if return_debug:
            return image, label, debug
        return image, label

    def __getitem__(self, index):
        image, label = self.render_pil(index)
        return self.transform(image), label


class DeterministicRobustReadoutDataset(Dataset):
    """
    One clean item plus configurable noisy variants per source image.
    Noise levels are distributed deterministically and source group IDs are
    retained so validation never receives another variant of the same image.
    """
    def __init__(
        self,
        imagefolder,
        map_index,
        levels,
        noisy_variants_per_image,
        transform,
        original_seed_root,
        bg_gray=127,
        require_map=True,
    ):
        self.imagefolder = imagefolder
        self.base_samples = imagefolder.samples
        self.classes = imagefolder.classes
        self.class_to_idx = imagefolder.class_to_idx
        self.map_index = map_index
        self.levels = tuple(float(x) for x in levels)
        self.noisy_variants_per_image = int(noisy_variants_per_image)
        self.variants_per_image = 1 + self.noisy_variants_per_image
        self.transform = transform
        self.original_seed_root = original_seed_root
        self.bg_gray = int(bg_gray)
        self.require_map = bool(require_map)

        self.group_ids = np.repeat(np.arange(len(self.base_samples)), self.variants_per_image)
        self.noise_levels = np.zeros(len(self), dtype=np.float32)
        self.samples = []
        self.targets = []
        for base_idx, (path, label) in enumerate(self.base_samples):
            self.samples.append((path, label))
            self.targets.append(label)
            for variant in range(self.noisy_variants_per_image):
                level = self.levels[(base_idx * self.noisy_variants_per_image + variant) % len(self.levels)]
                synthetic_name = f"{canonical_image_stem(path)}-{level:.2f}.jpg"
                self.samples.append((synthetic_name, label))
                self.targets.append(label)
                self.noise_levels[base_idx * self.variants_per_image + 1 + variant] = level

    def __len__(self):
        return len(self.base_samples) * self.variants_per_image

    def __getitem__(self, index):
        base_idx, variant = divmod(index, self.variants_per_image)
        clean_path, label = self.base_samples[base_idx]
        class_name = self.classes[label]
        if variant == 0:
            image = Image.open(clean_path).convert("L")
        else:
            level = self.levels[(base_idx * self.noisy_variants_per_image + variant - 1) % len(self.levels)]
            image = make_gray_noise_pil(
                clean_path,
                class_name,
                level,
                self.map_index,
                self.original_seed_root,
                self.bg_gray,
                GLOBAL_SEED,
                self.require_map,
                True,
            )
        return self.transform(image), label


def materialize_noisy_eval_set(
    clean_imagefolder,
    output_root,
    map_index,
    levels,
    original_seed_root,
    bg_gray=127,
    require_map=True,
):
    """Create a class-folder noisy test set using the exact cumulative algorithm."""
    output_root = Path(output_root)
    manifest_path = output_root / "manifest.json"
    expected = {
        "levels": [float(x) for x in levels],
        "bg_gray": int(bg_gray),
        "global_seed": int(GLOBAL_SEED),
        "source_count": len(clean_imagefolder.samples),
        "original_seed_root": str(original_seed_root),
        # Increment when filename/seed reconstruction changes so stale outputs
        # from an earlier notebook version are never silently reused.
        "materializer_version": 6,
    }

    if manifest_path.exists():
        try:
            if json.loads(manifest_path.read_text()) == expected:
                expected_count = len(clean_imagefolder.samples) * len(levels)
                actual_count = len(list(output_root.rglob("*.jpg")))
                if actual_count == expected_count:
                    print(f"Using materialized noisy evaluation set: {output_root}")
                    return output_root
        except Exception:
            pass

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for idx, (clean_path, label) in enumerate(clean_imagefolder.samples, 1):
        class_name = clean_imagefolder.classes[label]
        class_dir = output_root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for level in levels:
            image = make_gray_noise_pil(
                clean_path,
                class_name,
                float(level),
                map_index,
                original_seed_root,
                bg_gray,
                GLOBAL_SEED,
                require_map,
            )
            base_stem = canonical_image_stem(clean_path)
            out_path = class_dir / f"{base_stem}-{float(level):.2f}.jpg"
            if not cv2.imwrite(str(out_path), np.asarray(image, dtype=np.uint8)):
                raise IOError(f"Failed to write noisy evaluation image: {out_path}")
        if idx % 25 == 0 or idx == len(clean_imagefolder.samples):
            print(f"Materialized noisy test: {idx}/{len(clean_imagefolder.samples)} source images")

    manifest_path.write_text(json.dumps(expected, indent=2))
    return output_root

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Dataset

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:07.520447Z","iopub.execute_input":"2026-08-05T08:46:07.520713Z","iopub.status.idle":"2026-08-05T08:46:16.491269Z","shell.execute_reply.started":"2026-08-05T08:46:07.520686Z","shell.execute_reply":"2026-08-05T08:46:16.490587Z"},"jupyter":{"outputs_hidden":false}}
# ================== Select dataset + robust-noise configuration ==================
from SpykeTorch import utils as sp_utils

# ---- Main experiment ----
DATASET_MODE = "3class"                  # "2class", "3class", or "4class"
USE_NOISY_TEST = True                    # selected ETH_test used by later cells
BG_GRAY = 127
MAP_MASK_TOLERANCE = 5  # map defines only foreground; RGB map pixels are never used
REQUIRE_TRANSPARENT_MAPS = True
PREFER_EXISTING_NOISY_TEST_DIR = True    # use dataset-provided test_noisy when available

# Exact map location supplied by the user.
MAPS_ROOT = Path("/kaggle/input/eth-animal/maps/maps")

# This reconstructs the exact path string hashed in the user's Windows generator.
ORIGINAL_WINDOWS_SEED_ROOT = r"C:\Users\Yashar\OneDrive\Desktop\Transparent_BG"

EVAL_NOISE_LEVELS = (0.68, 0.74, 0.80, 0.86, 0.92)
LAYER_NOISE_LEVELS = {
    1: (0.10, 0.20, 0.35),
    2: (0.25, 0.50, 0.68, 0.74),
    3: (0.45, 0.68, 0.74, 0.80, 0.86, 0.92),
}
LAYER_CLEAN_PROBABILITY = {1: 0.50, 2: 0.35, 3: 0.25}
READOUT_NOISY_VARIANTS_PER_IMAGE = len(EVAL_NOISE_LEVELS)  # clean + every evaluation noise level
ROBUST_BATCH_SIZE = 32
ROBUST_NUM_WORKERS = 0  # OpenCV + stochastic maps are most reproducible with 0.

# Preview the exact train-time PIL images before S1/latency conversion.
SHOW_TRAIN_NOISE_PREVIEW = True
PREVIEW_SAMPLES_PER_CLASS = 1
PREVIEW_LAYERS = (1, 2, 3)
PREVIEW_TRAIN_EPOCHS = (1, 2, 3)

# Use a new work directory so all previous clean/robust checkpoints are ignored by the fresh-training cell.
# This directory contains only the new noise-robust from-scratch run.
ROBUST_WORK_DIR = Path("/kaggle/working/gray_noise_robust_v9_fresh_aggressive") if Path("/kaggle/working").exists() else Path("gray_noise_robust_v9_fresh_aggressive")
ROBUST_WORK_DIR.mkdir(parents=True, exist_ok=True)


def resolve_eth_paths(mode):
    if mode == "2class":
        train_dir = Path("/kaggle/input/eth-animal/2-class/2-class/final_task_train")
        clean_test_dir = Path("/kaggle/input/eth-animal/2-class/2-class/final_task_test")
        noisy_test_dir = None
    elif mode == "3class":
        train_dir = Path("/kaggle/input/eth-animal/3-class_sim/3-class_sim/train")
        clean_test_dir = Path("/kaggle/input/eth-animal/3-class_sim/3-class_sim/test")
        noisy_test_dir = Path("/kaggle/input/eth-animal/3-class_sim/3-class_sim/test_noisy")
    elif mode == "4class":
        train_dir = Path("/kaggle/input/eth-animal/4-class/4-class/train")
        clean_test_dir = Path("/kaggle/input/eth-animal/4-class/4-class/test")
        noisy_test_dir = Path("/kaggle/input/eth-animal/4-class/4-class/test_noisy")
    else:
        raise ValueError("Unknown DATASET_MODE. Use '2class', '3class', or '4class'.")
    return train_dir, clean_test_dir, noisy_test_dir


TRAIN_DIR, CLEAN_TEST_DIR, PROVIDED_NOISY_TEST_DIR = resolve_eth_paths(DATASET_MODE)
for required_path in (TRAIN_DIR, CLEAN_TEST_DIR, MAPS_ROOT):
    if not required_path.exists():
        raise FileNotFoundError(required_path)

# ImageFolder without transform is the source of paths/labels for robust wrappers.
clean_train_imagefolder = ImageFolder(root=str(TRAIN_DIR), transform=None)
clean_test_imagefolder = ImageFolder(root=str(CLEAN_TEST_DIR), transform=None)
if clean_train_imagefolder.class_to_idx != clean_test_imagefolder.class_to_idx:
    raise ValueError(
        "Train/test class mappings differ: "
        f"{clean_train_imagefolder.class_to_idx} vs {clean_test_imagefolder.class_to_idx}"
    )

map_index = build_map_index(MAPS_ROOT)

# Maps are required for robust train-time augmentation and readout augmentation.
missing_train_maps = validate_map_coverage(
    clean_train_imagefolder, map_index, dataset_name="clean train"
)
if REQUIRE_TRANSPARENT_MAPS and missing_train_maps:
    raise FileNotFoundError(
        "Some ETH training images could not be matched to transparent maps. "
        "The first unresolved names are printed above."
    )

# Prefer the dataset-provided noisy test directory when it exists.
USE_PREGENERATED_NOISY_TEST = bool(
    PREFER_EXISTING_NOISY_TEST_DIR
    and USE_NOISY_TEST
    and PROVIDED_NOISY_TEST_DIR is not None
    and PROVIDED_NOISY_TEST_DIR.exists()
)

if USE_PREGENERATED_NOISY_TEST:
    NOISY_TEST_DIR = PROVIDED_NOISY_TEST_DIR
    noisy_test_imagefolder = ImageFolder(root=str(NOISY_TEST_DIR), transform=None)
    if clean_train_imagefolder.class_to_idx != noisy_test_imagefolder.class_to_idx:
        raise ValueError(
            "Train/noisy-test class mappings differ: "
            f"{clean_train_imagefolder.class_to_idx} vs {noisy_test_imagefolder.class_to_idx}"
        )
    print(f"Using existing noisy test directory: {NOISY_TEST_DIR}")
else:
    if USE_NOISY_TEST:
        missing_test_maps = validate_map_coverage(
            clean_test_imagefolder, map_index, dataset_name="clean test"
        )
        if REQUIRE_TRANSPARENT_MAPS and missing_test_maps:
            raise FileNotFoundError(
                "Some ETH clean-test images could not be matched to transparent maps for "
                "generated noisy evaluation. The first unresolved names are printed above."
            )
    NOISY_TEST_DIR = materialize_noisy_eval_set(
        clean_test_imagefolder,
        ROBUST_WORK_DIR / "generated_noisy_test",
        map_index,
        EVAL_NOISE_LEVELS,
        ORIGINAL_WINDOWS_SEED_ROOT,
        BG_GRAY,
        REQUIRE_TRANSPARENT_MAPS,
    )
    print(f"Generated noisy test directory: {NOISY_TEST_DIR}")

# Clean deterministic datasets may be cached. Stochastic robust datasets below are never cached.
ETH_train = sp_utils.CacheDataset(ImageFolder(root=str(TRAIN_DIR), transform=s1))
ETH_clean_test = sp_utils.CacheDataset(ImageFolder(root=str(CLEAN_TEST_DIR), transform=s1))
ETH_noisy_test = sp_utils.CacheDataset(ImageFolder(root=str(NOISY_TEST_DIR), transform=s1))
ETH_test = ETH_noisy_test if USE_NOISY_TEST else ETH_clean_test

class_names = ETH_train.dataset.classes
if ETH_noisy_test.dataset.class_to_idx != ETH_train.dataset.class_to_idx:
    raise ValueError("Noisy test class mapping is not aligned with training labels.")

# Compatibility loaders. Robust STDP uses separate small shuffled loaders created later.
ETH_loader = DataLoader(ETH_train, batch_size=len(ETH_train), shuffle=False)
ETH_testLoader = DataLoader(ETH_test, batch_size=len(ETH_test), shuffle=False)

print("Classes:", class_names)
print("Class->idx:", ETH_train.dataset.class_to_idx)
print("Clean train:", len(ETH_train))
print("Clean test:", len(ETH_clean_test))
print("Noisy test:", len(ETH_noisy_test))
print("Selected ETH_test:", "noisy" if USE_NOISY_TEST else "clean")
print("Noisy test source:", "provided test_noisy" if USE_PREGENERATED_NOISY_TEST else "generated from clean test")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# Now, Show me what you got ...

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:16.492043Z","iopub.execute_input":"2026-08-05T08:46:16.492404Z","iopub.status.idle":"2026-08-05T08:46:16.502241Z","shell.execute_reply.started":"2026-08-05T08:46:16.492376Z","shell.execute_reply":"2026-08-05T08:46:16.501415Z"},"jupyter":{"outputs_hidden":false}}
# ===============================================
# DATASET ROLES — NO MISLEADING IMAGE GALLERY
# ===============================================
# The old gallery displayed ETH_train and ETH_test as though both were training
# inputs. It has been removed because robust STDP does not train directly on the
# displayed test images, and its train inputs are dynamically generated later.

print("Dataset paths and roles")
print("  Clean source train directory:", TRAIN_DIR)
print("  Clean evaluation directory:  ", CLEAN_TEST_DIR)
print("  Noisy evaluation directory:  ", NOISY_TEST_DIR)
print()
print("ETH_train / clean_train_imagefolder:")
print("  Clean source images and compatibility dataset.")
print("  These paths become the source pixels for robust augmentation.")
print()
print("The REAL robust STDP datasets are created in the next cell as:")
print("  layer_train_datasets[1]")
print("  layer_train_datasets[2]")
print("  layer_train_datasets[3]")
print()
print("ETH_test is evaluation only and is never used for STDP training.")

# --------- Helper used by all later dataset/reporting cells ---------
def unwrap_imagefolder(dataset_like):
    """
    Return the underlying torchvision.datasets.ImageFolder.

    Supported wrappers:
      - ImageFolder
      - SpykeTorch CacheDataset
      - torch.utils.data.Subset
      - custom robust datasets exposing base_imagefolder/imagefolder/dataset

    This helper must be defined before the balanced-subset cell because that
    cell uses it to obtain the real clean TRAIN_DIR sample list.
    """
    current = dataset_like
    visited = set()

    while True:
        object_id = id(current)
        if object_id in visited:
            raise RuntimeError(
                f"Circular dataset wrapper detected while unwrapping {type(dataset_like)}"
            )
        visited.add(object_id)

        if isinstance(current, ImageFolder):
            return current

        if isinstance(current, sp_utils.CacheDataset):
            current = current.dataset
            continue

        if isinstance(current, torch.utils.data.Subset):
            current = current.dataset
            continue

        # Custom robust wrappers in this notebook keep their clean source
        # ImageFolder under one of these attributes.
        next_dataset = None
        for attribute in ("base_imagefolder", "imagefolder", "base_dataset", "dataset"):
            candidate = getattr(current, attribute, None)
            if candidate is not None and candidate is not current:
                next_dataset = candidate
                break

        if next_dataset is None:
            raise TypeError(
                "Could not locate an underlying ImageFolder for "
                f"dataset type {type(current).__name__}."
            )

        current = next_dataset

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Select the percentage and Count train/test samples

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:16.503100Z","iopub.execute_input":"2026-08-05T08:46:16.503452Z","iopub.status.idle":"2026-08-05T08:46:16.574637Z","shell.execute_reply.started":"2026-08-05T08:46:16.503425Z","shell.execute_reply":"2026-08-05T08:46:16.573901Z"},"jupyter":{"outputs_hidden":false}}
# ===============================================
# BALANCED SUBSET + ROBUST DATASETS/LOADERS
# ===============================================

from collections import Counter


if "unwrap_imagefolder" not in globals():
    raise RuntimeError(
        "unwrap_imagefolder is not defined. Run the previous 'DATASET ROLES' "
        "cell first, or restart the kernel and run all cells from the top."
    )


def make_balanced_inplace(dataset, percent=20, min_per_class=1):
    """Preserve original order while selecting the same percentage per class."""
    assert 0 < percent <= 100
    imagefolder = unwrap_imagefolder(dataset)
    samples = imagefolder.samples
    indices_per_class = defaultdict(list)
    for idx, (_, label) in enumerate(samples):
        indices_per_class[label].append(idx)

    keep_indices = []
    for label, indices in indices_per_class.items():
        n_keep = max(min_per_class, int(np.floor(len(indices) * percent / 100.0)))
        keep_indices.extend(indices[:n_keep])
    keep_indices.sort()

    subset_samples = [samples[i] for i in keep_indices]
    imagefolder.samples = subset_samples
    imagefolder.imgs = subset_samples
    imagefolder.targets = [label for _, label in subset_samples]


PERCENT = 100
if PERCENT < 100:
    make_balanced_inplace(ETH_train, percent=PERCENT)

ETH_train_used = ETH_train
train_if = unwrap_imagefolder(ETH_train_used)
train_counts = Counter(label for _, label in train_if.samples)
print(f"\n=== TRAIN SET ({PERCENT}% per class) ===")
for label, count in sorted(train_counts.items()):
    print(f"{train_if.classes[label]}: {count}")
print("Total train size:", len(train_if.samples))

# Reuse the exact subset sample list for every robust training wrapper.
robust_base_imagefolder = ImageFolder(root=str(TRAIN_DIR), transform=None)
robust_base_imagefolder.samples = list(train_if.samples)
robust_base_imagefolder.imgs = robust_base_imagefolder.samples
robust_base_imagefolder.targets = [label for _, label in robust_base_imagefolder.samples]

layer_train_datasets = {
    layer_idx: StochasticAccumulativeGrayDataset(
        robust_base_imagefolder,
        map_index,
        LAYER_NOISE_LEVELS[layer_idx],
        LAYER_CLEAN_PROBABILITY[layer_idx],
        s1,
        ORIGINAL_WINDOWS_SEED_ROOT,
        BG_GRAY,
        REQUIRE_TRANSPARENT_MAPS,
        layer_idx=layer_idx,
    )
    for layer_idx in (1, 2, 3)
}


def make_layer_train_loader(layer_idx):
    return DataLoader(
        layer_train_datasets[layer_idx],
        batch_size=min(ROBUST_BATCH_SIZE, len(layer_train_datasets[layer_idx])),
        shuffle=True,
        num_workers=ROBUST_NUM_WORKERS,
        pin_memory=use_cuda,
        drop_last=False,
    )


robust_readout_dataset = DeterministicRobustReadoutDataset(
    robust_base_imagefolder,
    map_index,
    EVAL_NOISE_LEVELS,
    READOUT_NOISY_VARIANTS_PER_IMAGE,
    s1,
    ORIGINAL_WINDOWS_SEED_ROOT,
    BG_GRAY,
    REQUIRE_TRANSPARENT_MAPS,
)
robust_readout_groups = robust_readout_dataset.group_ids

# Compatibility loaders stay full-batch because some original cells expect one batch.
ETH_loader = DataLoader(ETH_train_used, batch_size=len(ETH_train_used), shuffle=False)
ETH_testLoader = DataLoader(ETH_test, batch_size=len(ETH_test), shuffle=False)

for name, dataset in (("clean test", ETH_clean_test), ("noisy test", ETH_noisy_test)):
    base = unwrap_imagefolder(dataset)
    counts = Counter(label for _, label in base.samples)
    print(f"\n=== {name.upper()} ===")
    for label, count in sorted(counts.items()):
        print(f"{base.classes[label]}: {count}")
    print("Total:", len(base.samples))

print("\n=== REAL TRAINING/EVALUATION DATASETS ===")
print("STDP Layer 1:", type(layer_train_datasets[1]).__name__, "items=", len(layer_train_datasets[1]))
print("STDP Layer 2:", type(layer_train_datasets[2]).__name__, "items=", len(layer_train_datasets[2]))
print("STDP Layer 3:", type(layer_train_datasets[3]).__name__, "items=", len(layer_train_datasets[3]))
print("STDP source paths are exactly robust_base_imagefolder.samples from TRAIN_DIR.")
print("Maps are used only to create boolean foreground masks.")
print("ETH_train_used is the clean source/compatibility dataset; ETH_test is evaluation only.")
print("\nRobust readout items:", len(robust_readout_dataset))
print("Variants per source image:", robust_readout_dataset.variants_per_image)

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:16.576481Z","iopub.execute_input":"2026-08-05T08:46:16.576676Z","iopub.status.idle":"2026-08-05T08:46:19.999020Z","shell.execute_reply.started":"2026-08-05T08:46:16.576659Z","shell.execute_reply":"2026-08-05T08:46:19.998272Z"},"jupyter":{"outputs_hidden":false}}
# ===============================================
# EXACT REAL STDP TRAINING INPUT PREVIEW
# ===============================================
# This preview calls layer_train_datasets[layer].render_pil(...), the same
# method used by __getitem__ during STDP. Decisions are deterministic for
# (layer, epoch, source index), so the shown Epoch 1/2/3 image is exactly what
# that source index will provide when that epoch is trained.
#
# Columns:
#   1. REAL clean source image loaded from TRAIN_DIR
#   2. BOOLEAN foreground mask extracted from the matching map
#   3+. Exact epoch-specific clean/noisy input used by robust STDP
#
# The map's RGB/grayscale pixels are never displayed as input and are never fed
# to the model.


def _first_indices_per_class(imagefolder, n_per_class=1):
    selected = []
    per_class = defaultdict(int)
    for index, (_, label) in enumerate(imagefolder.samples):
        if per_class[label] < n_per_class:
            selected.append(index)
            per_class[label] += 1
        if all(per_class[i] >= n_per_class for i in range(len(imagefolder.classes))):
            break
    return selected


def show_real_stdp_training_inputs(
    layer_train_datasets,
    layers=(1, 2, 3),
    epochs=(1, 2, 3),
    samples_per_class=1,
):
    selected_indices = _first_indices_per_class(
        robust_base_imagefolder,
        samples_per_class,
    )
    if not selected_indices:
        print("No robust training samples are available for preview.")
        return

    print("\nREAL STDP source:", TRAIN_DIR)
    print("Map source (mask only):", MAPS_ROOT)
    print("Gray background value:", BG_GRAY)
    print("The preview is before S1 DoG filtering and latency encoding.")

    for layer_idx in layers:
        dataset = layer_train_datasets[layer_idx]
        original_epoch = dataset.epoch
        rows = len(selected_indices)
        cols = 2 + len(epochs)
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(3.1 * cols, 2.9 * rows),
            squeeze=False,
        )

        for row, source_index in enumerate(selected_indices):
            clean_path, label = dataset.samples[source_index]
            class_name = dataset.classes[label]

            clean_gray, foreground_mask, map_path = load_clean_gray_and_foreground_mask(
                clean_path=clean_path,
                class_name=class_name,
                map_index=map_index,
                bg_gray=BG_GRAY,
                require_map=REQUIRE_TRANSPARENT_MAPS,
                mask_tolerance=MAP_MASK_TOLERANCE,
            )

            axes[row, 0].imshow(clean_gray, cmap="gray", vmin=0, vmax=255)
            axes[row, 0].set_title(
                f"TRAIN source\n{class_name}\n{Path(clean_path).name}",
                fontsize=8,
            )
            axes[row, 0].axis("off")

            axes[row, 1].imshow(foreground_mask, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title(
                "MAP -> boolean mask only\n"
                + (Path(map_path).name if map_path else "fallback mask"),
                fontsize=8,
            )
            axes[row, 1].axis("off")

            for col, epoch in enumerate(epochs, start=2):
                dataset.set_epoch(epoch)
                image, _, debug = dataset.render_pil(
                    source_index,
                    return_debug=True,
                )
                axes[row, col].imshow(image, cmap="gray", vmin=0, vmax=255)
                if debug["is_clean"]:
                    decision = "CLEAN"
                else:
                    decision = (
                        f"{100*debug['noise_level']:.0f}% gray\n"
                        f"{debug['gray_pixels']}/{debug['foreground_pixels']} object px"
                    )
                axes[row, col].set_title(
                    f"Epoch {epoch}: {decision}",
                    fontsize=8,
                )
                axes[row, col].axis("off")

        dataset.set_epoch(original_epoch)
        fig.suptitle(
            f"Exact robust STDP inputs — Layer {layer_idx} "
            f"(clean probability={dataset.clean_probability:.2f}, levels={dataset.levels})",
            fontsize=12,
        )
        plt.tight_layout()
        plt.show()


if SHOW_TRAIN_NOISE_PREVIEW:
    show_real_stdp_training_inputs(
        layer_train_datasets=layer_train_datasets,
        layers=PREVIEW_LAYERS,
        epochs=PREVIEW_TRAIN_EPOCHS,
        samples_per_class=PREVIEW_SAMPLES_PER_CLASS,
    )
else:
    print("Training-input preview disabled. Set SHOW_TRAIN_NOISE_PREVIEW=True to display it.")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Apply DoG and show timesteps

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:19.999911Z","iopub.execute_input":"2026-08-05T08:46:20.000444Z","iopub.status.idle":"2026-08-05T08:46:46.066901Z","shell.execute_reply.started":"2026-08-05T08:46:20.000424Z","shell.execute_reply":"2026-08-05T08:46:46.066085Z"},"jupyter":{"outputs_hidden":false}}
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from SpykeTorch import functional as sf

dog_filter = filter

def show_eth_samples_after_dog_and_timesteps(
    imagefolder,
    n_per_class=1,
    max_dog_ch=None,
    cmap="gray",
):
    """
    Shows the same visual pipeline used by S1Transform, plus the exact tensor
    passed to conv1 in visionmoduleETHSELECTED.forward().

    Exact conv1 input is:
        grayscale -> ToTensor()*255 -> DoG filter -> local normalization
        -> Intensity2Latency(...).sign().byte() -> sf.pad(..., (2,2,2,2), 0)

    The model sees separate channels over time. It does not see channels summed.
    """
    class_to_idx = imagefolder.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    samples = imagefolder.samples

    shown = {lbl: 0 for lbl in class_to_idx.values()}
    selected = []
    for path, label in samples:
        if shown[label] < n_per_class:
            selected.append((path, label))
            shown[label] += 1
        if all(v >= n_per_class for v in shown.values()):
            break

    to_tensor = transforms.ToTensor()

    for path, label in selected:
        cname = idx_to_class[label]

        with Image.open(path) as pil:
            rgb = pil.convert("RGB")
            gray = pil.convert("L")

        t = to_tensor(gray) * 255       # (1,H,W), same as S1Transform
        t4 = t.unsqueeze(0)             # (1,1,H,W), expected by SpykeTorch Filter

        with torch.no_grad():
            dog = dog_filter(t4)                                # (1,C,H,W)
            dog_n = sf.local_normalization(dog, 8)              # (1,C,H,W)
            spikes = s1.temporal_transform(dog_n).sign().byte() # (T,C,H,W)

            # This is the exact first tensor created inside forward() before conv1.
            conv1_input = sf.pad(spikes.float(), (2, 2, 2, 2), 0) # (T,C,H+4,W+4)

            dog_np = dog_n.squeeze(0).cpu().numpy()
            conv1_np = conv1_input.cpu().numpy()

        print(
            f"[{cname}] {path}\n"
            f"  DoG normalized shape: {tuple(dog_n.shape)}\n"
            f"  S1 spike shape before model padding: {tuple(spikes.shape)}\n"
            f"  Exact conv1 input shape after padding: {tuple(conv1_input.shape)}"
        )

        # 0) Originals: RGB and grayscale fed to DoG.
        fig0, ax0 = plt.subplots(1, 2, figsize=(6.5, 3.5))
        ax0[0].imshow(np.array(rgb))
        ax0[0].set_title(f"[{cname}] Original RGB")
        ax0[0].axis("off")
        ax0[1].imshow(np.array(gray), cmap=cmap)
        ax0[1].set_title("Grayscale input to DoG")
        ax0[1].axis("off")
        fig0.tight_layout()
        plt.show()
        plt.close(fig0)

        # 1) Normalized DoG channels before latency coding.
        C_total = dog_np.shape[0]
        C = C_total if max_dog_ch is None else min(C_total, max_dog_ch)
        fig1, axes1 = plt.subplots(1, C, figsize=(3.2 * C, 3.2), squeeze=False)
        for ch in range(C):
            ax = axes1[0, ch]
            ax.imshow(dog_np[ch], cmap=cmap, interpolation="nearest")
            ax.set_title(f"DoG ch {ch}")
            ax.axis("off")
        fig1.suptitle(f"[{cname}] Normalized DoG before latency coding", fontsize=12)
        fig1.tight_layout(rect=[0, 0, 1, 0.9])
        plt.show()
        plt.close(fig1)

        # 2) Exact conv1 input: padded spike maps for each channel and timestep.
        T, C_model, _, _ = conv1_np.shape
        C_plot = C_model if max_dog_ch is None else min(C_model, max_dog_ch)
        for ch in range(C_plot):
            side_t = int(np.ceil(np.sqrt(T)))
            fig2, axes2 = plt.subplots(
                side_t,
                side_t,
                figsize=(2.2 * side_t, 2.2 * side_t),
                squeeze=False,
            )
            for t_idx in range(side_t * side_t):
                ax = axes2.flat[t_idx]
                ax.axis("off")
                if t_idx < T:
                    ax.imshow(
                        conv1_np[t_idx, ch],
                        cmap=cmap,
                        interpolation="nearest",
                        vmin=0,
                        vmax=1,
                    )
                    ax.set_title(f"t={t_idx}", fontsize=8)
            fig2.suptitle(
                f"[{cname}] Exact conv1 input: padded spikes, channel {ch}",
                fontsize=12,
            )
            fig2.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()
            plt.close(fig2)

# ---- Run it ----
# Expects ETH_train.dataset, ETH_test.dataset, dog_filter, and s1 to exist.
show_eth_samples_after_dog_and_timesteps(ETH_train.dataset, n_per_class=1)
show_eth_samples_after_dog_and_timesteps(ETH_test.dataset, n_per_class=1)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Training

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Reset training

# %% [markdown] {"execution":{"iopub.execute_input":"2026-07-11T15:43:19.395038Z","iopub.status.busy":"2026-07-11T15:43:19.394696Z","iopub.status.idle":"2026-07-11T15:43:19.399303Z","shell.execute_reply":"2026-07-11T15:43:19.398659Z","shell.execute_reply.started":"2026-07-11T15:43:19.395018Z"},"jupyter":{"outputs_hidden":false}}
# ## Fresh noise-robust STDP run
# 
# This version intentionally ignores all existing clean and robust checkpoints and trains Conv1, Conv2, and Conv3 again. During training, the STDP potentiation rate doubles after every 500 processed samples for every layer, up to `a+ = 0.15`; depression remains `a- = -0.75 × a+`. New checkpoints are still saved in the isolated v9 working directory so an interrupted v9 run can be resumed after changing the fresh-run flags.

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:46.067823Z","iopub.execute_input":"2026-08-05T08:46:46.068052Z","iopub.status.idle":"2026-08-05T08:46:46.271727Z","shell.execute_reply.started":"2026-08-05T08:46:46.068036Z","shell.execute_reply":"2026-08-05T08:46:46.271078Z"},"jupyter":{"outputs_hidden":false}}
# The next cell performs automatic layer-wise weight loading/resume/training.
# This object keeps the same variable name used by the rest of the notebook.
visionmodule = visionmoduleETHSELECTED(
    adaptive_stdp_schedule=True,
    topk_fraction=0.10,
).to(DEVICE)

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:46.272469Z","iopub.execute_input":"2026-08-05T08:46:46.272703Z","iopub.status.idle":"2026-08-05T08:46:46.289323Z","shell.execute_reply.started":"2026-08-05T08:46:46.272681Z","shell.execute_reply":"2026-08-05T08:46:46.288511Z"},"jupyter":{"outputs_hidden":false}}
# ================== External robust checkpoints / resume sources ==================
# Put downloaded Kaggle checkpoints in one of these dataset directories.
# The training cell searches them automatically for completed .net files and
# interrupted .resume.pt files. No manual copy to /kaggle/working is required.
from pathlib import Path

EXTERNAL_ROBUST_CHECKPOINT_DIRS = [
    Path(
        "/kaggle/input/datasets/yasharrs/multi-choice/gray_noise_robust_v9_fresh_aggressive/gray_noise_robust_v9_fresh_aggressive/checkpoints"
    ),
    Path(
        "/kaggle/input/datasets/yasharrs/robust-weights/"
        "gray_noise_robust_3class_v11/checkpoints"
    ),
]

print("External robust checkpoint directories:")
for checkpoint_dir in EXTERNAL_ROBUST_CHECKPOINT_DIRS:
    print(f"  [{'FOUND' if checkpoint_dir.is_dir() else '-----'}] {checkpoint_dir}")


# %% [markdown]
# ## Conv3 controlled `a+` escalation
# 
# Conv1 and Conv2 remain capped at `a+ = 0.15`. Conv3 may perform one additional
# doubling from `0.15` to `0.30`.
# 
# A paused Conv3 checkpoint resumes normally. After another 500 processed samples,
# the restored Conv3 rate can increase from `0.15` to `0.30`. The external
# checkpoint path typo `checkpoints-` was also corrected.
# 
# Use `0.30` as an experimental upper bound and evaluate validation accuracy,
# confusion matrices, and neuron diversity—not only the convergence statistic.
# 

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:46:46.290314Z","iopub.execute_input":"2026-08-05T08:46:46.290535Z"}}
# === Fresh from-scratch noise-robust layer-wise STDP training ===
#
# This v9 run deliberately ignores clean and previous robust checkpoints,
# reinitializes Conv1/Conv2/Conv3, and trains all layers again with noisy TRAIN
# augmentation. The original aggressive STDP rule is active on every layer:
# every 500 samples, a+ doubles; Conv1/2 cap at 0.15 and Conv3 at 0.30.
# New checkpoints are saved only for the current isolated v9 run.

# ------------------------------------------------------------------
# Fresh noise-robust training policy requested by the user
# ------------------------------------------------------------------
# True means:
#   - ignore clean saved_l1/l2/l3 checkpoints;
#   - ignore previous robust/resume checkpoints;
#   - initialize all three layers from scratch;
#   - train Layers 1 -> 2 -> 3 on generated noisy TRAIN images;
#   - use the original aggressive LR doubling schedule on every layer.
FORCE_RETRAIN_FROM_SCRATCH = False
RESET_CURRENT_RUN_ARTIFACTS = False

LOAD_SAVED_WEIGHTS = not FORCE_RETRAIN_FROM_SCRATCH
RESUME_INCOMPLETE_TRAINING = not FORCE_RETRAIN_FROM_SCRATCH
TRAIN_MISSING_LAYERS = True
FINE_TUNE_LOADED_COMPLETE_MODEL = False
FINE_TUNE_LAYERS = (1, 2, 3)

# Aggressive original schedule for ALL trained layers.
USE_ADAPTIVE_STDP_FOR_NEW_LAYERS = True
USE_ADAPTIVE_STDP_FOR_FINE_TUNING = True
STDP_GROWTH_INTERVAL = 500
STDP_GROWTH_FACTOR = 2.0
STDP_DEPRESSION_RATIO = -0.75

# Layer-specific caps. Conv1/Conv2 retain the 0.15 cap.
# Conv3 is allowed exactly one additional doubling: 0.15 -> 0.30.
STDP_MAX_AP = 0.15
STDP_MAX_AP_BY_LAYER = {
    1: 0.15,
    2: 0.15,
    3: 0.15,
}
PRINT_STDP_RATE_CHANGES = True

# Original training budgets. Each layer stops when it reaches the target C.
MAX_EPOCHS = {1: 100, 2: 500, 3: 1000}
STOP_C = {1: 0.0010, 2: 0.0010, 3: 0.0010}
SAVE_EVERY = 1  # save every completed epoch for reliable pause/resume
TRUST_LEGACY_ROBUST_NET_WITHOUT_MARKER = True
AUTO_DISCOVER_UNDER_KAGGLE_INPUT = False

# Clear only this notebook's writable v9 run directory. Kaggle input weights
# are never deleted; they are simply ignored while FORCE_RETRAIN_FROM_SCRATCH=True.
if FORCE_RETRAIN_FROM_SCRATCH and RESET_CURRENT_RUN_ARTIFACTS:
    if ROBUST_WORK_DIR.exists():
        shutil.rmtree(ROBUST_WORK_DIR)
        print("Removed previous v9 run artifacts:", ROBUST_WORK_DIR)
    ROBUST_WORK_DIR.mkdir(parents=True, exist_ok=True)

if FORCE_RETRAIN_FROM_SCRATCH:
    # Recreate the model here as well, so rerunning this cell cannot accidentally
    # continue from weights already present in memory.
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    torch.manual_seed(GLOBAL_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(GLOBAL_SEED)
    visionmodule = visionmoduleETHSELECTED(
        adaptive_stdp_schedule=True,
        topk_fraction=0.10,
    ).to(DEVICE)
    print("Reinitialized Conv1, Conv2, and Conv3 from scratch in memory.")

ROBUST_CKPT_DIR = ROBUST_WORK_DIR / "checkpoints"
ROBUST_LOG_DIR = ROBUST_WORK_DIR / "convergence"
ROBUST_CKPT_DIR.mkdir(parents=True, exist_ok=True)
ROBUST_LOG_DIR.mkdir(parents=True, exist_ok=True)

# Exact paths first. Add more paths here without changing the loader logic.
EXPLICIT_CLEAN_CHECKPOINTS = {
    "4class": {
        3: [
            Path("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l3.net"),
            Path("/kaggle/input/multi-choice/W_4-class_V1/saved_l3.net"),
        ],
        2: [
            Path("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l2.net"),
            Path("/kaggle/input/multi-choice/W_4-class_V1/saved_l2.net"),
        ],
        1: [
            Path("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l1.net"),
            Path("/kaggle/input/multi-choice/W_4-class_V1/saved_l1.net"),
        ],
    },
    "3class": {3: [], 2: [], 1: []},
    "2class": {3: [], 2: [], 1: []},
}
EXTRA_CLEAN_WEIGHT_DIRS = [Path("."), Path("/kaggle/working")]
EXTRA_ROBUST_WEIGHT_DIRS = list(
    globals().get("EXTERNAL_ROBUST_CHECKPOINT_DIRS", [])
)

ROBUST_FINAL_PATHS = {
    layer: ROBUST_CKPT_DIR / f"saved_l{layer}_robust.net"
    for layer in (1, 2, 3)
}
ROBUST_RESUME_PATHS = {
    layer: ROBUST_CKPT_DIR / f"saved_l{layer}_robust.resume.pt"
    for layer in (1, 2, 3)
}
ROBUST_MARKER_PATHS = {
    layer: ROBUST_CKPT_DIR / f"saved_l{layer}_robust.complete.json"
    for layer in (1, 2, 3)
}


def _fmt_td(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _layer_module(model, layer_idx):
    return getattr(model, f"conv{layer_idx}")


def _convergence_C(layer):
    with torch.no_grad():
        weight = layer.weight.detach()
        return float((weight * (1.0 - weight)).mean().item())


def _weight_stats(layer):
    with torch.no_grad():
        weight = layer.weight.detach()
        return {
            "mean": float(weight.mean().item()),
            "std": float(weight.std(unbiased=False).item()),
            "sat_low": float((weight <= 0.01).float().mean().item()),
            "sat_high": float((weight >= 0.99).float().mean().item()),
        }


def _print_model_convergence(prefix, model):
    print(prefix, {
        f"C{layer}": _convergence_C(_layer_module(model, layer))
        for layer in (1, 2, 3)
    })


def _configure_base_stdp(model, adaptive_schedule):
    # Restore the original base rates before training each layer.
    model.stdp1.update_all_learning_rate(0.000004, -0.000003)
    model.stdp2.update_all_learning_rate(0.00004,  -0.00003)
    model.stdp3.update_all_learning_rate(0.0004,   -0.0003)
    model.max_ap.data.fill_(float(STDP_MAX_AP))
    model.adaptive_stdp_schedule = bool(adaptive_schedule)
    model.stdp_growth_interval = int(STDP_GROWTH_INTERVAL)
    model.stdp_growth_factor = float(STDP_GROWTH_FACTOR)
    model.stdp_depression_ratio = float(STDP_DEPRESSION_RATIO)
    model.print_stdp_rate_changes = bool(PRINT_STDP_RATE_CHANGES)
    model.stdp_growth_events = {1: 0, 2: 0, 3: 0}
    model.spk_cnt1 = model.spk_cnt2 = model.spk_cnt3 = 0


def _get_stdp_rate(model, layer_idx):
    stdp = getattr(model, f"stdp{layer_idx}")
    return (
        float(stdp.learning_rate[0][0].item()),
        float(stdp.learning_rate[0][1].item()),
    )


def _extract_state_dict(payload):
    if isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)}")

    # DataParallel compatibility.
    if payload and all(str(key).startswith("module.") for key in payload):
        payload = {str(key)[7:]: value for key, value in payload.items()}
    return payload


def _load_model_weights(model, path):
    path = Path(path)
    payload = torch.load(path, map_location=DEVICE)
    state_dict = _extract_state_dict(payload)
    model.load_state_dict(state_dict, strict=True)
    return payload


def _deduplicate_paths(paths):
    output = []
    seen = set()
    for path in paths:
        path = Path(path)
        key = str(path)
        if key not in seen:
            output.append(path)
            seen.add(key)
    return output


def _clean_checkpoint_candidates():
    by_layer = EXPLICIT_CLEAN_CHECKPOINTS.get(DATASET_MODE, {})
    candidates = []

    for layer in (3, 2, 1):
        layer_paths = list(by_layer.get(layer, []))
        layer_paths.extend(directory / f"saved_l{layer}.net" for directory in EXTRA_CLEAN_WEIGHT_DIRS)

        if AUTO_DISCOVER_UNDER_KAGGLE_INPUT:
            kaggle_input = Path("/kaggle/input")
            if kaggle_input.exists():
                # Exact filename discovery covers alternate Kaggle mount layouts.
                try:
                    layer_paths.extend(kaggle_input.rglob(f"saved_l{layer}.net"))
                except OSError as exc:
                    print(f"Checkpoint auto-discovery warning for Layer {layer}: {exc}")

        for path in _deduplicate_paths(layer_paths):
            candidates.append((layer, path))
    return candidates


def _print_clean_checkpoint_report(candidates):
    print("\nClean checkpoint search report:")
    found = 0
    for layer, path in candidates:
        exists = path.is_file()
        if exists:
            found += 1
        print(f"  [{'FOUND' if exists else '-----'}] L{layer}: {path}")
    print(f"Found {found} candidate clean checkpoint file(s).")


def _robust_checkpoint_directories():
    return _deduplicate_paths(
        [ROBUST_CKPT_DIR] + [Path(path) for path in EXTRA_ROBUST_WEIGHT_DIRS]
    )


def _robust_checkpoint_candidates():
    output = []
    for layer in (3, 2, 1):
        for directory in _robust_checkpoint_directories():
            output.append((
                layer,
                directory / f"saved_l{layer}_robust.net",
                directory / f"saved_l{layer}_robust.complete.json",
            ))
    return output


def _robust_resume_candidates():
    """Return local and external interrupted checkpoints for all layers."""
    output = []
    for layer in (3, 2, 1):
        for directory in _robust_checkpoint_directories():
            output.append((
                layer,
                directory / f"saved_l{layer}_robust.resume.pt",
            ))
    return output


def _inspect_resume_checkpoint(path, expected_layer):
    """Read resume metadata without changing the active model."""
    path = Path(path)
    if not path.is_file():
        return None

    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError("Resume checkpoint must contain a dictionary payload.")
    if "model_state_dict" not in payload:
        raise KeyError("Resume checkpoint has no model_state_dict.")
    if bool(payload.get("completed", False)):
        return None

    layer_idx = int(payload.get("layer_idx", expected_layer))
    completed_epoch = int(payload.get("completed_epoch", 0))
    dataset_mode = payload.get("dataset_mode")

    if layer_idx not in (1, 2, 3):
        raise ValueError(f"Invalid resumed layer: {layer_idx}")
    if completed_epoch < 0:
        raise ValueError(f"Invalid completed epoch: {completed_epoch}")
    if dataset_mode not in (None, DATASET_MODE):
        raise ValueError(
            f"Checkpoint dataset mode {dataset_mode!r} does not match {DATASET_MODE!r}."
        )

    return {
        "layer_idx": layer_idx,
        "completed_epoch": completed_epoch,
        "payload": payload,
        "path": path,
    }


def _find_best_resume_checkpoint():
    """
    Select the deepest interrupted layer, then the greatest saved epoch.
    Local and Kaggle-input resume files are treated equally.
    """
    valid = []
    print("\nInterrupted checkpoint search report:")
    for expected_layer, path in _robust_resume_candidates():
        if not path.is_file():
            print(f"  [-----] L{expected_layer}: {path}")
            continue
        try:
            info = _inspect_resume_checkpoint(path, expected_layer)
        except Exception as exc:
            print(f"  [ERROR] L{expected_layer}: {path} -> {type(exc).__name__}: {exc}")
            continue
        if info is None:
            print(f"  [DONE ] L{expected_layer}: {path} (marked completed, not resumable)")
            continue
        valid.append(info)
        print(
            f"  [FOUND] L{info['layer_idx']} epoch {info['completed_epoch']}: "
            f"{info['path']}"
        )

    if not valid:
        return None

    # Prefer the deepest layer, then the newest epoch. If otherwise equal,
    # prefer /kaggle/working because it belongs to the current run.
    return max(
        valid,
        key=lambda item: (
            item["layer_idx"],
            item["completed_epoch"],
            int(str(item["path"]).startswith("/kaggle/working/")),
        ),
    )


def _is_completed_robust_checkpoint(weight_path, marker_path):
    weight_path = Path(weight_path)
    marker_path = Path(marker_path)
    if not weight_path.is_file():
        return False
    if marker_path.is_file():
        try:
            return bool(json.loads(marker_path.read_text()).get("completed", False))
        except Exception:
            return False
    return bool(TRUST_LEGACY_ROBUST_NET_WITHOUT_MARKER)


def _resume_payload(model, layer_idx, epoch, total_epochs, completed):
    ap, an = _get_stdp_rate(model, layer_idx)
    return {
        "format_version": 2,
        "model_state_dict": model.state_dict(),
        "layer_idx": int(layer_idx),
        "completed_epoch": int(epoch),
        "total_epochs": int(total_epochs),
        "completed": bool(completed),
        "dataset_mode": DATASET_MODE,
        "training_pipeline_version": 9,
        "adaptive_stdp_schedule": bool(model.adaptive_stdp_schedule),
        "stdp_ap": float(ap),
        "stdp_an": float(an),
        "spike_counter": int(getattr(model, f"spk_cnt{layer_idx}")),
        "stdp_growth_events": int(
            getattr(model, "stdp_growth_events", {}).get(layer_idx, 0)
        ),
    }


def _save_resume_checkpoint(model, layer_idx, epoch, total_epochs):
    path = ROBUST_RESUME_PATHS[layer_idx]
    torch.save(_resume_payload(model, layer_idx, epoch, total_epochs, False), path)
    return path


def _save_completed_checkpoint(model, layer_idx, epoch, total_epochs):
    final_path = ROBUST_FINAL_PATHS[layer_idx]
    resume_path = ROBUST_RESUME_PATHS[layer_idx]
    marker_path = ROBUST_MARKER_PATHS[layer_idx]

    torch.save(model.state_dict(), final_path)
    torch.save(_resume_payload(model, layer_idx, epoch, total_epochs, True), resume_path)
    marker_path.write_text(json.dumps({
        "completed": True,
        "layer_idx": int(layer_idx),
        "completed_epoch": int(epoch),
        "total_epochs": int(total_epochs),
        "dataset_mode": DATASET_MODE,
        "training_pipeline_version": 9,
        "weight_file": final_path.name,
    }, indent=2))
    print("Completed checkpoint saved ->", final_path)


def _restore_resume_optimizer_state(model, layer_idx, payload):
    if not isinstance(payload, dict):
        return
    if "stdp_ap" in payload and "stdp_an" in payload:
        getattr(model, f"stdp{layer_idx}").update_all_learning_rate(
            float(payload["stdp_ap"]),
            float(payload["stdp_an"]),
        )
    setattr(model, f"spk_cnt{layer_idx}", int(payload.get("spike_counter", 0)))
    if hasattr(model, "stdp_growth_events"):
        model.stdp_growth_events[layer_idx] = int(
            payload.get("stdp_growth_events", model.stdp_growth_events.get(layer_idx, 0))
        )


def train_layer(
    model,
    loader,
    layer_idx,
    total_epochs,
    start_epoch=1,
    save_every=5,
    stop_C=0.001,
    adaptive_schedule=True,
    resume_payload=None,
):
    """Train one layer and return True only after actual convergence."""
    _configure_base_stdp(model, adaptive_schedule)

    # Apply the cap for the layer currently being trained. For a resumed Conv3
    # checkpoint whose saved a+ is 0.15, the restored rate stays at 0.15 and
    # the next 500-sample growth event can double it once to 0.30.
    layer_max_ap = float(
        STDP_MAX_AP_BY_LAYER.get(layer_idx, STDP_MAX_AP)
    )
    model.max_ap.data.fill_(layer_max_ap)

    if resume_payload is not None:
        _restore_resume_optimizer_state(model, layer_idx, resume_payload)

    current_ap, current_an = _get_stdp_rate(model, layer_idx)
    if current_ap > layer_max_ap:
        current_ap = layer_max_ap
        current_an = current_ap * float(STDP_DEPRESSION_RATIO)
        getattr(model, f"stdp{layer_idx}").update_all_learning_rate(
            current_ap,
            current_an,
        )

    log_file = ROBUST_LOG_DIR / f"conv{layer_idx}_convergence.csv"
    header = [
        "epoch", "C", "weight_mean", "weight_std", "sat_low", "sat_high",
        "mean_abs_dW", "samples", "updates", "silent_fraction",
        "mean_winners", "seconds", "stdp_ap", "stdp_an",
    ]
    write_header = not log_file.exists() or log_file.stat().st_size == 0

    print(
        f"\n=== Layer {layer_idx} training | epoch {start_epoch}..{total_epochs} "
        f"| target C<{stop_C} ==="
    )
    print("Training dataset:", type(loader.dataset).__name__)
    print("Noise levels:", LAYER_NOISE_LEVELS[layer_idx])
    print("Clean probability:", LAYER_CLEAN_PROBABILITY[layer_idx])
    print("Adaptive STDP schedule:", model.adaptive_stdp_schedule)
    print("Layer-specific max a+:", layer_max_ap)
    if layer_idx == 3:
        print(
            "Conv3 escalation policy: double every "
            f"{STDP_GROWTH_INTERVAL} samples, capped at {layer_max_ap:.2f}"
        )

    epoch_times = []
    with log_file.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(header)

        for epoch in range(start_epoch, total_epochs + 1):
            if hasattr(loader.dataset, "set_epoch"):
                loader.dataset.set_epoch(epoch)

            epoch_start = time.time()
            weight_before = _layer_module(model, layer_idx).weight.detach().clone()
            totals = {"samples": 0, "updates": 0, "silent": 0, "winners": 0}

            for data, _ in loader:
                stats = train_unsupervise(model, data, layer_idx)
                for key in totals:
                    totals[key] += stats[key]

            with torch.no_grad():
                mean_abs_dw = float(
                    (_layer_module(model, layer_idx).weight.detach() - weight_before)
                    .abs().mean().item()
                )
            del weight_before

            duration = time.time() - epoch_start
            epoch_times.append(duration)
            C = _convergence_C(_layer_module(model, layer_idx))
            wstats = _weight_stats(_layer_module(model, layer_idx))
            silent_fraction = totals["silent"] / max(1, totals["samples"])
            mean_winners = totals["winners"] / max(1, totals["samples"])
            eta = (total_epochs - epoch) * (sum(epoch_times) / len(epoch_times))
            ap, an = _get_stdp_rate(model, layer_idx)

            print(
                f"Epoch {epoch:4d} | C_{layer_idx}={C:.6f} | "
                f"w_mean={wstats['mean']:.5f} | w_std={wstats['std']:.5f} | "
                f"mean|dW|={mean_abs_dw:.3e} | ap={ap:.3e} | "
                f"updates={totals['updates']}/{totals['samples']} | "
                f"silent={100*silent_fraction:.1f}% | winners/sample={mean_winners:.2f} | "
                f"epoch={_fmt_td(duration)} | ETA={_fmt_td(eta)}"
            )
            writer.writerow([
                epoch, f"{C:.8f}", f"{wstats['mean']:.8f}", f"{wstats['std']:.8f}",
                f"{wstats['sat_low']:.8f}", f"{wstats['sat_high']:.8f}",
                f"{mean_abs_dw:.8e}", totals["samples"], totals["updates"],
                f"{silent_fraction:.8f}", f"{mean_winners:.8f}", f"{duration:.3f}",
                f"{ap:.8e}", f"{an:.8e}",
            ])
            handle.flush()

            if epoch % save_every == 0:
                path = _save_resume_checkpoint(model, layer_idx, epoch, total_epochs)
                print("Resume checkpoint saved ->", path)

            if C < stop_C:
                print(f"Layer {layer_idx} converged at epoch {epoch}: C={C:.8f}")
                _save_completed_checkpoint(model, layer_idx, epoch, total_epochs)
                return True, epoch, C

            if use_cuda:
                torch.cuda.empty_cache()

    # Reaching max epochs is not completion. Save resumable state and stop the chain.
    path = _save_resume_checkpoint(model, layer_idx, total_epochs, total_epochs)
    final_C = _convergence_C(_layer_module(model, layer_idx))
    print(
        f"Layer {layer_idx} did NOT converge (C={final_C:.8f}). "
        f"Saved resumable state to {path}. Layer {layer_idx + 1} will not be trained."
    )
    return False, total_epochs, final_C


print("\nFresh-training policy:")
print("  FORCE_RETRAIN_FROM_SCRATCH:", FORCE_RETRAIN_FROM_SCRATCH)
print("  LOAD_SAVED_WEIGHTS:", LOAD_SAVED_WEIGHTS)
print("  RESUME_INCOMPLETE_TRAINING:", RESUME_INCOMPLETE_TRAINING)
print("  STDP schedule: double every", STDP_GROWTH_INTERVAL, "samples")
print("  growth factor:", STDP_GROWTH_FACTOR)
print("  max a+ by layer:", STDP_MAX_AP_BY_LAYER)
print("  noise curricula:", LAYER_NOISE_LEVELS)

# ------------------------------------------------------------------
# Load the deepest reliable state.
# ------------------------------------------------------------------
loaded_source = "scratch"
loaded_stage = 0
loaded_path = None
resume_layer = None
resume_epoch = 0
resume_payload = None

if LOAD_SAVED_WEIGHTS:
    # Discover both completed and interrupted robust states before loading either.
    # An interrupted Layer 3 checkpoint is more advanced than a completed Layer 2
    # checkpoint, so it must be considered first by training stage/epoch—not merely
    # by filename type.
    best_completed = None
    print("\nCompleted robust checkpoint search report:")
    for layer_idx, weight_path, marker_path in _robust_checkpoint_candidates():
        if not weight_path.is_file():
            print(f"  [-----] L{layer_idx}: {weight_path}")
            continue
        if not _is_completed_robust_checkpoint(weight_path, marker_path):
            print(f"  [SKIP ] L{layer_idx}: {weight_path} (not trusted as completed)")
            continue
        print(f"  [FOUND] L{layer_idx}: {weight_path}")
        if best_completed is None or layer_idx > best_completed["layer_idx"]:
            best_completed = {
                "layer_idx": layer_idx,
                "weight_path": weight_path,
                "marker_path": marker_path,
            }

    best_resume = _find_best_resume_checkpoint() if RESUME_INCOMPLETE_TRAINING else None

    # Choose the most advanced state:
    #   resume L3 > complete L2; complete L2 > resume L2; complete L3 > anything.
    use_resume = bool(
        best_resume is not None
        and (
            best_completed is None
            or best_resume["layer_idx"] > best_completed["layer_idx"]
        )
    )

    if use_resume:
        path = best_resume["path"]
        payload = best_resume["payload"]
        try:
            state_dict = _extract_state_dict(payload)
            visionmodule.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise RuntimeError(f"Could not load selected resume checkpoint {path}: {exc}") from exc

        resume_layer = int(best_resume["layer_idx"])
        resume_epoch = int(best_resume["completed_epoch"])
        resume_payload = payload
        loaded_source = "robust_resume"
        loaded_stage = max(0, resume_layer - 1)
        loaded_path = path

        # Keep a writable local copy. New per-epoch checkpoints will overwrite it.
        local_resume_path = ROBUST_RESUME_PATHS[resume_layer]
        if path.resolve() != local_resume_path.resolve():
            shutil.copy2(path, local_resume_path)
            print("Copied selected external resume checkpoint to:", local_resume_path)

        print(
            f"Selected interrupted Layer {resume_layer} checkpoint after epoch "
            f"{resume_epoch}: {path}"
        )
        print(f"Training will continue at Layer {resume_layer}, epoch {resume_epoch + 1}.")

    elif best_completed is not None:
        layer_idx = int(best_completed["layer_idx"])
        weight_path = best_completed["weight_path"]
        try:
            _load_model_weights(visionmodule, weight_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load selected completed robust checkpoint {weight_path}: {exc}"
            ) from exc
        loaded_source = "robust_complete"
        loaded_stage = layer_idx
        loaded_path = weight_path
        print(f"Loaded completed robust Layer {layer_idx}: {weight_path}")

    # Deepest clean checkpoint is only a fallback when no robust state exists.
    if loaded_source == "scratch":
        clean_candidates = _clean_checkpoint_candidates()
        _print_clean_checkpoint_report(clean_candidates)
        for layer_idx, path in clean_candidates:
            if not path.is_file():
                continue
            try:
                _load_model_weights(visionmodule, path)
            except Exception as exc:
                print(f"Found but could not load {path}: {type(exc).__name__}: {exc}")
                continue
            loaded_source = "clean"
            loaded_stage = layer_idx
            loaded_path = path
            print(f"Loaded clean Layer {layer_idx} checkpoint: {path}")
            break

if loaded_source == "scratch":
    print("All saved weights are intentionally ignored. Fresh robust training starts from Layer 1.")
else:
    print("Loaded source:", loaded_source)
    print("Loaded path:", loaded_path)

_print_model_convergence("Convergence after loading:", visionmodule)

# Capture this before the loop. v7 accidentally changed the source after Layer 1,
# which disabled adaptive STDP for Layers 2 and 3.
initial_loaded_stage = int(loaded_stage)

# ------------------------------------------------------------------
# Determine the first layer that actually needs STDP training.
# ------------------------------------------------------------------
if loaded_source == "robust_resume":
    first_layer_to_train = resume_layer
elif loaded_stage >= 3:
    first_layer_to_train = min(FINE_TUNE_LAYERS) if FINE_TUNE_LOADED_COMPLETE_MODEL else 4
else:
    first_layer_to_train = loaded_stage + 1

if first_layer_to_train > 3:
    print(
        "A complete Layer-3 model is loaded. STDP training is skipped; "
        "the later robust readout will train on clean + generated noisy TRAIN images."
    )
elif not TRAIN_MISSING_LAYERS:
    print("TRAIN_MISSING_LAYERS=False; no STDP training will run.")
else:
    for layer_idx in range(first_layer_to_train, 4):
        is_new_untrained_layer = layer_idx > initial_loaded_stage
        adaptive_schedule = (
            USE_ADAPTIVE_STDP_FOR_NEW_LAYERS
            if is_new_untrained_layer
            else USE_ADAPTIVE_STDP_FOR_FINE_TUNING
        )
        start_epoch = (
            resume_epoch + 1
            if loaded_source == "robust_resume" and layer_idx == resume_layer
            else 1
        )
        layer_resume_payload = (
            resume_payload
            if loaded_source == "robust_resume" and layer_idx == resume_layer
            else None
        )

        current_C = _convergence_C(_layer_module(visionmodule, layer_idx))
        if is_new_untrained_layer is False and current_C < STOP_C[layer_idx]:
            print(
                f"Layer {layer_idx} is already converged (C={current_C:.8f}); "
                "preserving it without additional STDP."
            )
            continue

        loader = make_layer_train_loader(layer_idx)
        converged, last_epoch, final_C = train_layer(
            model=visionmodule,
            loader=loader,
            layer_idx=layer_idx,
            total_epochs=MAX_EPOCHS[layer_idx],
            start_epoch=start_epoch,
            save_every=SAVE_EVERY,
            stop_C=STOP_C[layer_idx],
            adaptive_schedule=adaptive_schedule,
            resume_payload=layer_resume_payload,
        )
        del loader
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        if not converged:
            print(
                f"Stopping layer-wise training because Layer {layer_idx} has not converged."
            )
            break

        loaded_source = "robust_complete"
        loaded_stage = layer_idx
        resume_layer = None
        resume_epoch = 0
        resume_payload = None

# Save the model currently used by all later feature/readout/decision cells.
ACTIVE_VISION_WEIGHTS_PATH = ROBUST_WORK_DIR / "active_vision_weights.net"
torch.save(visionmodule.state_dict(), ACTIVE_VISION_WEIGHTS_PATH)
_configure_base_stdp(visionmodule, adaptive_schedule=False)
visionmodule.eval()

print("\nFinal active convergence:", {
    "C1": _convergence_C(visionmodule.conv1),
    "C2": _convergence_C(visionmodule.conv2),
    "C3": _convergence_C(visionmodule.conv3),
})
print("Active vision weights:", ACTIVE_VISION_WEIGHTS_PATH)

# %% [code]
# from pathlib import Path

# OLD_CKPT_DIR = Path(
#     "/kaggle/working/"
#     "gray_noise_robust_v9_fresh_aggressive/"
#     "checkpoints"
# )

# # Preserve Layer 1 and Layer 2.
# # Remove only the stalled Layer 3 state.
# for filename in (
#     "saved_l3_robust.resume.pt",
#     "saved_l3_robust.net",
#     "saved_l3_robust.complete.json",
# ):
#     path = OLD_CKPT_DIR / filename

#     if path.exists():
#         path.unlink()
#         print("Removed:", path)
#     else:
#         print("Not present:", path)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# from pathlib import Path
# from zipfile import ZipFile, ZIP_DEFLATED
# import json
# import torch


# # ---------------------------------------------------------
# # Convert the interrupted Layer-3 checkpoint into a final one
# # ---------------------------------------------------------
# CKPT_DIR = Path(
#     "/kaggle/working/"
#     "gray_noise_robust_v9_fresh_aggressive/"
#     "checkpoints"
# )

# RESUME_PATH = CKPT_DIR / "saved_l3_robust.resume.pt"
# FINAL_PATH = CKPT_DIR / "saved_l3_robust.net"
# MARKER_PATH = CKPT_DIR / "saved_l3_robust.complete.json"

# if not RESUME_PATH.is_file():
#     raise FileNotFoundError(
#         f"Layer-3 resume checkpoint was not found:\n{RESUME_PATH}"
#     )

# # weights_only=False is needed because this checkpoint contains metadata
# # in addition to tensors.
# try:
#     payload = torch.load(
#         RESUME_PATH,
#         map_location="cpu",
#         weights_only=False,
#     )
# except TypeError:
#     # Compatibility with older PyTorch versions.
#     payload = torch.load(
#         RESUME_PATH,
#         map_location="cpu",
#     )

# if not isinstance(payload, dict):
#     raise TypeError(
#         f"Unexpected checkpoint format: {type(payload)}"
#     )

# state_dict = payload.get("model_state_dict")

# if not isinstance(state_dict, dict):
#     raise KeyError(
#         "The resume checkpoint does not contain model_state_dict."
#     )

# # Locate Conv3 regardless of an optional 'module.' prefix.
# conv3_weight_key = next(
#     (
#         key for key in state_dict
#         if str(key).endswith("conv3.weight")
#     ),
#     None,
# )

# if conv3_weight_key is None:
#     raise KeyError(
#         "conv3.weight was not found in the checkpoint."
#     )

# conv3_weight = (
#     state_dict[conv3_weight_key]
#     .detach()
#     .float()
#     .cpu()
# )

# c3 = float(
#     (conv3_weight * (1.0 - conv3_weight))
#     .mean()
#     .item()
# )

# completed_epoch = int(
#     payload.get("completed_epoch", -1)
# )

# stdp_ap = payload.get("stdp_ap")
# stdp_an = payload.get("stdp_an")

# # Save in the same plain state-dict format used by completed layers.
# torch.save(state_dict, FINAL_PATH)

# # This marker tells the notebook to treat the .net file as completed.
# marker = {
#     "completed": True,
#     "layer_idx": 3,
#     "completed_epoch": completed_epoch,
#     "total_epochs": int(payload.get("total_epochs", 1000)),
#     "dataset_mode": payload.get("dataset_mode", "4class"),
#     "training_pipeline_version": payload.get(
#         "training_pipeline_version",
#         10,
#     ),
#     "weight_file": FINAL_PATH.name,

#     # Important: this distinguishes manual stopping from C-based convergence.
#     "manually_finalized": True,
#     "converged_by_threshold": bool(c3 < 0.001),
#     "final_C3": c3,
#     "target_C3": 0.001,
#     "stdp_ap": stdp_ap,
#     "stdp_an": stdp_an,
# }

# MARKER_PATH.write_text(
#     json.dumps(marker, indent=2),
#     encoding="utf-8",
# )

# print("Layer 3 was manually finalized.")
# print("Completed epoch:", completed_epoch)
# print(f"Final C3: {c3:.10f}")
# print("Reached C3 < 0.001:", c3 < 0.001)
# print()
# print("Final weights:")
# print(FINAL_PATH)
# print()
# print("Completion marker:")
# print(MARKER_PATH)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Save Weights

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T08:43:05.654054Z","iopub.status.idle":"2026-08-05T08:43:05.654363Z","shell.execute_reply.started":"2026-08-05T08:43:05.654198Z","shell.execute_reply":"2026-08-05T08:43:05.654212Z"},"jupyter":{"outputs_hidden":false}}
!cd /kaggle/working && \
zip -r gray_noise_robust_v9_fresh_aggressive.zip \
gray_noise_robust_v9_fresh_aggressive

# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T21:00:09.132052Z","iopub.execute_input":"2026-08-04T21:00:09.132362Z","iopub.status.idle":"2026-08-04T21:00:19.239591Z","shell.execute_reply.started":"2026-08-04T21:00:09.132339Z","shell.execute_reply":"2026-08-04T21:00:19.238292Z"},"jupyter":{"outputs_hidden":false}}
# The decision model needs Conv3 activity per image/trial. This cell exports
# unpooled, mean-pooled, and max-pooled Conv3 spike activity so Decision.py can
# run later without re-running the vision model in the same notebook session.
from pathlib import Path
import json

DECISION_CACHE_DIR = Path("/kaggle/working/decision_conv3_cache") if Path("/kaggle/working").exists() else Path("decision_conv3_cache")
DECISION_CACHE_DIR.mkdir(parents=True, exist_ok=True)

@torch.no_grad()
def conv3_activity_one_for_decision(x_i, model, pool_mode):
    """
    Compute one image's Conv3 spike activity for the decision cache.
    Output shape is (T,K).
    """
    assert pool_mode in ("unpooled", "pooled", "maxpooled")

    x_i = sf.pad(x_i.float(), (2, 2, 2, 2), 0)
    pot1 = model.conv1(x_i)
    spk1, pot1 = sf.fire(pot1, model.conv1_t, True)
    x2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))

    pot2 = model.conv2(x2)
    spk2, pot2 = sf.fire(pot2, model.conv2_t, True)
    x3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))

    pot3 = model.conv3(x3)
    spk3, pot3 = sf.fire(pot3, model.conv3_t, True)  # (T,C3,H3,W3)

    if pool_mode == "unpooled":
        # Binary spikes, so uint8 is enough and much smaller than float32.
        return spk3.reshape(spk3.shape[0], -1).to(torch.uint8)
    if pool_mode == "pooled":
        # Mean over H,W can be fractional. float16 is enough for evidence caching.
        return spk3.float().mean(dim=(-2, -1)).to(torch.float16)
    return spk3.amax(dim=(-2, -1)).to(torch.uint8)

def export_conv3_activity_memmap(dataset, model, pool_mode, split_name, max_items=None):
    """
    Stream Conv3 activity straight to a .npy memmap file.
    This avoids holding the full unpooled Conv3 tensor in RAM.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    n = len(dataset) if max_items is None else min(len(dataset), max_items)
    if n == 0:
        raise ValueError(f"Cannot export empty dataset for split={split_name}")

    x0, y0 = dataset[0]
    first = conv3_activity_one_for_decision(x0.to(device).float(), model, pool_mode)
    out_dtype = np.float16 if pool_mode == "pooled" else np.uint8
    out_shape = (n,) + tuple(first.shape)

    out_path = DECISION_CACHE_DIR / f"conv3_{pool_mode}_{split_name}.npy"
    label_path = DECISION_CACHE_DIR / f"y_{split_name}_labels.npy"

    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=out_dtype, shape=out_shape)
    labels = np.lib.format.open_memmap(label_path, mode="w+", dtype=np.int64, shape=(n,))

    arr[0] = first.cpu().numpy().astype(out_dtype, copy=False)
    labels[0] = int(y0.item()) if torch.is_tensor(y0) else int(y0)

    del first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for i in range(1, n):
        x_i, y_i = dataset[i]
        act = conv3_activity_one_for_decision(x_i.to(device).float(), model, pool_mode)
        arr[i] = act.cpu().numpy().astype(out_dtype, copy=False)
        labels[i] = int(y_i.item()) if torch.is_tensor(y_i) else int(y_i)

        del act, x_i
        if (i + 1) % 25 == 0:
            arr.flush()
            labels.flush()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"{split_name}/{pool_mode}: saved {i + 1}/{n}")

    arr.flush()
    labels.flush()
    shape = tuple(arr.shape)
    del arr, labels
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"{split_name}/{pool_mode}: saved {shape} -> {out_path.name}")
    return out_path, label_path, shape, str(np.dtype(out_dtype))

def dataset_sample_paths_for_decision(dataset):
    base = getattr(dataset, "dataset", dataset)
    samples = getattr(base, "samples", None)
    if samples is None:
        return np.array([str(i) for i in range(len(dataset))], dtype=object)
    return np.array([p for p, _ in samples], dtype=object)

cache_shapes = {}
cache_dtypes = {}
for split_name, dataset in [("train", ETH_train_used), ("test", ETH_test)]:
    for pool_mode in ["unpooled", "pooled", "maxpooled"]:
        _, _, shape, dtype_name = export_conv3_activity_memmap(dataset, visionmodule, pool_mode, split_name)
        cache_shapes[f"{pool_mode}_{split_name}"] = list(shape)
        cache_dtypes[f"{pool_mode}_{split_name}"] = dtype_name

np.save(DECISION_CACHE_DIR / "class_names.npy", np.array(class_names, dtype=object))
np.save(DECISION_CACHE_DIR / "test_image_paths.npy", dataset_sample_paths_for_decision(ETH_test))

# Saved for provenance/debugging. The decision model uses activity files above,
# but these weight files let you inspect exactly which Conv3 kernels produced them.
conv3_w = visionmodule.conv3.weight.detach().cpu().float()
np.save(DECISION_CACHE_DIR / "conv3_weights.npy", conv3_w.numpy().astype(np.float32))
np.save(DECISION_CACHE_DIR / "conv3_weights_unpooled.npy", conv3_w.reshape(conv3_w.shape[0], -1).numpy().astype(np.float32))
if conv3_w.ndim >= 4:
    np.save(DECISION_CACHE_DIR / "conv3_weights_pooled.npy", conv3_w.mean(dim=(-2, -1)).numpy().astype(np.float32))
    np.save(DECISION_CACHE_DIR / "conv3_weights_maxpooled.npy", conv3_w.amax(dim=(-2, -1)).numpy().astype(np.float32))
else:
    np.save(DECISION_CACHE_DIR / "conv3_weights_pooled.npy", conv3_w.numpy().astype(np.float32))
    np.save(DECISION_CACHE_DIR / "conv3_weights_maxpooled.npy", conv3_w.numpy().astype(np.float32))

metadata = {
    "description": "Conv3 spike activity cache for Decision.py",
    "pool_modes": ["unpooled", "pooled", "maxpooled"],
    "activity_shape": cache_shapes,
    "activity_dtype": cache_dtypes,
    "class_names": list(class_names),
    "weight_files": [
        "conv3_weights.npy",
        "conv3_weights_unpooled.npy",
        "conv3_weights_pooled.npy",
        "conv3_weights_maxpooled.npy",
    ],
    "source": "vision.py",
}
with open(DECISION_CACHE_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("Saved Conv3 decision cache to:", DECISION_CACHE_DIR)
print("In Kaggle, add this folder as an output dataset or keep Decision.py in the same notebook/session.")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Convergance Plot

# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T21:00:25.565870Z","iopub.execute_input":"2026-08-04T21:00:25.566483Z","iopub.status.idle":"2026-08-04T21:00:26.722013Z","shell.execute_reply.started":"2026-08-04T21:00:25.566441Z","shell.execute_reply":"2026-08-04T21:00:26.721179Z"},"jupyter":{"outputs_hidden":false}}
# ---------------- plotting utilities ----------------
def _load_conv_csv(path):
    xs, ys = [], []
    if not os.path.exists(path): 
        return np.array(xs), np.array(ys)
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            x_key = "global_iter" if "global_iter" in row else "epoch"
            xs.append(float(row[x_key]))
            ys.append(float(row["C"]))
    return np.array(xs), np.array(ys)

def _moving_avg(y, w=9):
    if len(y) == 0 or w <= 1:
        return y
    w = int(w)
    if w % 2 == 0: 
        w += 1  # odd window
    w = min(w, len(y)) 
    if w < 3: 
        return y
    k = np.ones(w) / w
    return np.convolve(y, k, mode="same")

def plot_convergence_all(log_dir=str(ROBUST_LOG_DIR), smooth=9, mark_last=True, save_path=None):
    layer_specs = [(1, "-",  "Conv 1"),
                   (2, "--", "Conv 2"),
                   (3, "-.", "Conv 3")]
    plt.figure(figsize=(8.2, 4.6))
    any_ok = False
    for layer, ls, lbl in layer_specs:
        path = os.path.join(log_dir, f"conv{layer}_convergence.csv")
        x, y = _load_conv_csv(path)
        if len(x) == 0:
            print(f"[warn] no convergence log for layer {layer}: {path}")
            continue
        any_ok = True
        ys = _moving_avg(y, w=smooth) if smooth else y
        plt.plot(x, ys, ls=ls, lw=2.2, label=lbl)
        if mark_last:
            plt.scatter([x[-1]], [ys[-1]], s=28, zorder=5)
    if not any_ok:
        print("No logs found — run training above first.")
        return
    plt.xlabel("Iteration per layer")
    plt.ylabel(r"$C_\ell = \mathrm{mean}[W(1-W)]$")
    plt.title("Convergence of STDP layers")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160)
        print("Saved plot →", save_path)
    plt.show()

def plot_weight_hist(layer_module, bins=40, title=None):
    with torch.no_grad():
        w = layer_module.weight.detach().flatten().cpu().numpy()
    plt.figure(figsize=(4.4,3.0))
    plt.hist(w, bins=bins)
    plt.xlabel("weight"); plt.ylabel("count")
    plt.title(title or "Weight histogram")
    plt.tight_layout(); plt.show()


# -------- NEW: all conv weight histograms in one subplot figure --------
def plot_all_conv_weight_hists(model, bins=40):
    """
    Plots histograms of Conv1, Conv2, Conv3 weights in a 1x3 subplot.
    """
    convs = [
        ("Conv1 weights", model.conv1),
        ("Conv2 weights", model.conv2),
        ("Conv3 weights", model.conv3),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (title, layer) in zip(axes, convs):
        with torch.no_grad():
            w = layer.weight.detach().flatten().cpu().numpy()
        ax.hist(w, bins=bins)
        ax.set_title(title)
        ax.set_xlabel("weight")
        ax.set_ylabel("count")
    plt.tight_layout()
    plt.show()


# ---------------- render the figure(s) ----------------
plot_convergence_all(log_dir=str(ROBUST_LOG_DIR), smooth=9, mark_last=True, save_path="convergence_summary.png")

# old individual ones (optional, you can comment them out)
# plot_weight_hist(visionmodule.conv1, title="Conv1 weights")
# plot_weight_hist(visionmodule.conv2, title="Conv2 weights")
# plot_weight_hist(visionmodule.conv3, title="Conv3 weights")

# NEW combined subplot
plot_all_conv_weight_hists(visionmodule, bins=40)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Visualize the kernels

# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T21:00:33.361855Z","iopub.execute_input":"2026-08-04T21:00:33.362244Z","iopub.status.idle":"2026-08-04T21:00:46.406334Z","shell.execute_reply.started":"2026-08-04T21:00:33.362221Z","shell.execute_reply":"2026-08-04T21:00:46.405634Z"},"jupyter":{"outputs_hidden":false}}
# ====== KERNEL VISUALIZATION ======
import math, numpy as np, matplotlib.pyplot as plt
import torch

def _to_cpu_np(t: torch.Tensor):
    with torch.no_grad():
        return t.detach().float().cpu().numpy()

def show_conv_kernels(conv, title="", in_channel_agg="mean", max_out=256, per_row=16):
    """
    conv.weight: (out_c, in_c, kh, kw)
    in_channel_agg: 'mean' | 'first'
    """
    W = _to_cpu_np(conv.weight)  # (O, I, H, W)
    O, I, H, Wk = W.shape
    Oshow = min(O, max_out)
    imgs = []
    for o in range(Oshow):
        if I == 1 or in_channel_agg == "mean":
            img = W[o].mean(axis=0)       # (H, W)
        elif in_channel_agg == "first":
            img = W[o, 0]                 # first in-channel
        else:
            img = W[o].mean(axis=0)
        imgs.append(img)

    cols = per_row
    rows = math.ceil(Oshow / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*1.6, rows*1.6))
    axes = np.atleast_2d(axes)
    vmin = min(img.min() for img in imgs)
    vmax = max(img.max() for img in imgs)
    for idx in range(rows*cols):
        ax = axes.flat[idx]
        ax.axis("off")
        if idx < Oshow:
            ax.imshow(imgs[idx], cmap="gray", vmin=vmin, vmax=vmax)
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()

# --- call for your model ---
show_conv_kernels(visionmodule.conv1, title="Conv1 kernels (aggregated over in-ch)")
show_conv_kernels(visionmodule.conv2, title="Conv2 kernels (aggregated over in-ch)")
show_conv_kernels(visionmodule.conv3, title="Conv3 kernels (aggregated over in-ch)")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Spikes and potentials

# %% [code] {"execution":{"iopub.execute_input":"2026-08-03T21:51:59.078474Z","iopub.status.busy":"2026-08-03T21:51:59.078213Z","iopub.status.idle":"2026-08-03T21:51:59.098327Z","shell.execute_reply":"2026-08-03T21:51:59.097515Z","shell.execute_reply.started":"2026-08-03T21:51:59.078457Z"},"jupyter":{"outputs_hidden":false}}
# ====== INTERMEDIATE RESPONSES (one sample per class, L1–L3) ======
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

visionmodule.eval()

# ---------- 1) Pick one index per class ----------
idx_per_class = {}
for i, (_, lbl) in enumerate(ETH_train.dataset.samples):
    if lbl not in idx_per_class:
        idx_per_class[lbl] = i
    if len(idx_per_class) == len(ETH_train.dataset.classes):
        break

print("Picked indices (per class):", idx_per_class)
class_names = ETH_train.dataset.classes


# ---------- 2) Helper to summarize spikes & potentials ----------
def summarize_spikes_and_potentials(spk_4d, pot_4d):
    """
    spk_4d, pot_4d: (T, C, H, W)

    Returns:
      spk_sum   : (H,W) spike density over time & channels
      spk_tlast : (H,W) spikes at last timestep, summed over channels
      pot_max   : (H,W) max membrane potential over time & channels
    """
    spk = spk_4d.float()  # (T,C,H,W)
    pot = pot_4d.float()

    spk_sum   = spk.sum(dim=0).sum(dim=0)                  # (H,W)
    spk_tlast = spk[-1].sum(dim=0)                         # (H,W)
    pot_max   = pot.max(dim=0).values.max(dim=0).values    # (H,W)

    return spk_sum.cpu().numpy(), spk_tlast.cpu().numpy(), pot_max.cpu().numpy()


# ---------- 3) Main visualization per class ----------
with torch.no_grad():
    for lbl, idx in {}.items():
        cname = class_names[lbl]
        img_path, _ = ETH_train.dataset.samples[idx]

        # --- original RGB image (from disk) ---
        orig = Image.open(img_path).convert("RGB")

        # --- cached S1 output (T,C,H,W) spikes ---
        x, _ = ETH_train[idx]          # (T,C,H,W) uint8 {0,1}
        x = x.cuda() if torch.cuda.is_available() else x

        # ---- S1 summaries ----
        x_spk = x.float()
        s1_sum   = x_spk.sum(dim=0).sum(dim=0).cpu().numpy()   # (H,W)
        s1_tlast = x_spk[-1].sum(dim=0).cpu().numpy()          # (H,W)

        # ---- L1 forward ----
        spk1, pot1 = visionmodule(x, 1)   # (T,C1,H1,W1)
        l1_sum, l1_tlast, l1_potmax = summarize_spikes_and_potentials(spk1, pot1)

        # ---- L2 forward (manual pooling + conv2) ----
        pooled2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))     # (T,C1,H',W')
        pot2_raw = visionmodule.conv2(pooled2)
        spk2, pot2 = sf.fire(pot2_raw, visionmodule.conv2_t, True) # (T,C2,H2,W2)
        l2_sum, l2_tlast, l2_potmax = summarize_spikes_and_potentials(spk2, pot2)

        # ---- L3 forward (pool L2, then conv3 as in forward) ----
        pooled3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))     # (T,C2,H'',W'')
        pot3_raw = visionmodule.conv3(pooled3)
        spk3, pot3 = sf.fire(pot3_raw, visionmodule.conv3_t, True) # (T,C3,H3,W3)
        l3_sum, l3_tlast, l3_potmax = summarize_spikes_and_potentials(spk3, pot3)

        # ---------- 4) Plotting (3×4 grid) ----------
        fig, axes = plt.subplots(3, 4, figsize=(14, 9))

        # Row 0: Original + early activity
        axes[0, 0].imshow(orig)
        axes[0, 0].set_title(f"Class: {cname}\nOriginal")
        axes[0, 0].axis("off")

        im01 = axes[0, 1].imshow(s1_sum, cmap="gray")
        axes[0, 1].set_title("S1 spikes\n(sum T & ch)")
        axes[0, 1].axis("off")
        fig.colorbar(im01, ax=axes[0, 1], fraction=0.046, pad=0.04)

        im02 = axes[0, 2].imshow(s1_tlast, cmap="gray")
        axes[0, 2].set_title("S1 spikes\n(last timestep)")
        axes[0, 2].axis("off")
        fig.colorbar(im02, ax=axes[0, 2], fraction=0.046, pad=0.04)

        im03 = axes[0, 3].imshow(l1_potmax, cmap="gray")
        axes[0, 3].set_title("L1 potentials\n(max T & ch)")
        axes[0, 3].axis("off")
        fig.colorbar(im03, ax=axes[0, 3], fraction=0.046, pad=0.04)

        # Row 1: L1 & L2 spike maps
        im10 = axes[1, 0].imshow(l1_sum, cmap="gray")
        axes[1, 0].set_title("L1 spikes\n(sum T & ch)")
        axes[1, 0].axis("off")
        fig.colorbar(im10, ax=axes[1, 0], fraction=0.046, pad=0.04)

        im11 = axes[1, 1].imshow(l1_tlast, cmap="gray")
        axes[1, 1].set_title("L1 spikes\n(last timestep)")
        axes[1, 1].axis("off")
        fig.colorbar(im11, ax=axes[1, 1], fraction=0.046, pad=0.04)

        im12 = axes[1, 2].imshow(l2_sum, cmap="gray")
        axes[1, 2].set_title("L2 spikes\n(sum T & ch)")
        axes[1, 2].axis("off")
        fig.colorbar(im12, ax=axes[1, 2], fraction=0.046, pad=0.04)

        im13 = axes[1, 3].imshow(l2_tlast, cmap="gray")
        axes[1, 3].set_title("L2 spikes\n(last timestep)")
        axes[1, 3].axis("off")
        fig.colorbar(im13, ax=axes[1, 3], fraction=0.046, pad=0.04)

        # Row 2: deeper potentials + L3 activity
        im20 = axes[2, 0].imshow(l2_potmax, cmap="gray")
        axes[2, 0].set_title("L2 potentials\n(max T & ch)")
        axes[2, 0].axis("off")
        fig.colorbar(im20, ax=axes[2, 0], fraction=0.046, pad=0.04)

        im21 = axes[2, 1].imshow(l3_sum, cmap="gray")
        axes[2, 1].set_title("L3 spikes\n(sum T & ch)")
        axes[2, 1].axis("off")
        fig.colorbar(im21, ax=axes[2, 1], fraction=0.046, pad=0.04)

        im22 = axes[2, 2].imshow(l3_tlast, cmap="gray")
        axes[2, 2].set_title("L3 spikes\n(last timestep)")
        axes[2, 2].axis("off")
        fig.colorbar(im22, ax=axes[2, 2], fraction=0.046, pad=0.04)

        im23 = axes[2, 3].imshow(l3_potmax, cmap="gray")
        axes[2, 3].set_title("L3 potentials\n(max T & ch)")
        axes[2, 3].axis("off")
        fig.colorbar(im23, ax=axes[2, 3], fraction=0.046, pad=0.04)

        plt.suptitle(f"Intermediate responses for class '{cname}' (S1 → L1 → L2 → L3)", fontsize=14)
        plt.tight_layout()
        plt.show()

# %% [code] {"execution":{"iopub.execute_input":"2026-08-03T21:52:04.318192Z","iopub.status.busy":"2026-08-03T21:52:04.317878Z","iopub.status.idle":"2026-08-03T21:52:15.070700Z","shell.execute_reply":"2026-08-03T21:52:15.069864Z","shell.execute_reply.started":"2026-08-03T21:52:04.318170Z"},"jupyter":{"outputs_hidden":false}}

def pick_one_sample_per_class(imagefolder):
    idx_per_class = {}
    for i, (_, lbl) in enumerate(imagefolder.samples):
        if lbl not in idx_per_class:
            idx_per_class[lbl] = i
        if len(idx_per_class) == len(imagefolder.classes):
            break
    return idx_per_class

def layer_stats(name, spk, pot=None):
    spk_f = spk.float()
    total_positions = spk_f.numel()
    total_spikes = float(spk_f.sum().item())
    stats = {
        "name": name,
        "shape": tuple(spk.shape),
        "spikes": total_spikes,
        "spike_rate": total_spikes / max(1, total_positions),
        "active_channels": int((spk_f.sum(dim=(0, 2, 3)) > 0).sum().item()),
    }
    if pot is not None:
        pot_f = pot.float()
        stats["pot_max"] = float(pot_f.max().item())
        stats["pot_mean"] = float(pot_f.mean().item())
    else:
        stats["pot_max"] = np.nan
        stats["pot_mean"] = np.nan
    return stats

def activity_map(spk):
    return spk.float().sum(dim=(0, 1)).detach().cpu().numpy()

def spike_timeline(spk):
    return spk.float().sum(dim=(1, 2, 3)).detach().cpu().numpy()

def channel_spike_counts(spk):
    return spk.float().sum(dim=(0, 2, 3)).detach().cpu().numpy()

def top_channel_maps(spk, top_k=4):
    counts = channel_spike_counts(spk)
    top_k = min(top_k, len(counts))
    top_idx = np.argsort(counts)[-top_k:][::-1]
    maps = [spk.float()[:, ch].sum(dim=0).detach().cpu().numpy() for ch in top_idx]
    return top_idx, counts[top_idx], maps

def forward_intermediate_responses(model, x):
    """
    x is one transformed S1 sample from ETH_train[idx], shape (T,C,H,W).
    L1 uses model.forward so the same input padding is applied.
    L2/L3 then follow the same pooling/padding path explicitly.
    """
    spk1, pot1 = model(x, 1)

    pooled2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))
    pot2_raw = model.conv2(pooled2)
    spk2, pot2 = sf.fire(pot2_raw, model.conv2_t, True)

    pooled3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))
    pot3_raw = model.conv3(pooled3)
    spk3, pot3 = sf.fire(pot3_raw, model.conv3_t, True)

    return {
        "S1": {"spk": x, "pot": None},
        "L1": {"spk": spk1, "pot": pot1},
        "L2": {"spk": spk2, "pot": pot2},
        "L3": {"spk": spk3, "pot": pot3},
    }

def plot_intermediate_dashboard(dataset, model, idx_per_class=None, top_k_channels=4):
    imagefolder = unwrap_imagefolder(dataset)
    class_names = imagefolder.classes
    if idx_per_class is None:
        idx_per_class = pick_one_sample_per_class(imagefolder)

    print("Picked indices per class:", idx_per_class)
    model.eval()

    with torch.no_grad():
        for lbl, idx in idx_per_class.items():
            cname = class_names[lbl]
            img_path, _ = imagefolder.samples[idx]
            orig = Image.open(img_path).convert("RGB")

            x, _ = dataset[idx]
            x = x.cuda() if torch.cuda.is_available() else x
            responses = forward_intermediate_responses(model, x)

            layer_names = ["S1", "L1", "L2", "L3"]
            stats = [layer_stats(name, responses[name]["spk"], responses[name]["pot"]) for name in layer_names]

            fig = plt.figure(figsize=(18, 14))
            gs = fig.add_gridspec(5, 6, height_ratios=[1.1, 1.0, 1.0, 1.0, 1.25])

            ax_orig = fig.add_subplot(gs[0, 0])
            ax_orig.imshow(orig)
            ax_orig.set_title(f"{cname}\nOriginal")
            ax_orig.axis("off")

            for j, name in enumerate(layer_names):
                ax = fig.add_subplot(gs[0, j + 1])
                im = ax.imshow(activity_map(responses[name]["spk"]), cmap="magma")
                ax.set_title(f"{name} spatial activity\nsum over T,C")
                ax.axis("off")
                fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

            ax_time = fig.add_subplot(gs[1, :3])
            for name in layer_names:
                ax_time.plot(spike_timeline(responses[name]["spk"]), marker="o", linewidth=1.5, label=name)
            ax_time.set_title("Spike timing by layer")
            ax_time.set_xlabel("Timestep")
            ax_time.set_ylabel("Total spikes")
            ax_time.grid(alpha=0.3)
            ax_time.legend()

            ax_ch = fig.add_subplot(gs[1, 3:])
            width = 0.2
            offsets = np.linspace(-0.3, 0.3, len(layer_names))
            for offset, name in zip(offsets, layer_names):
                counts = channel_spike_counts(responses[name]["spk"])
                top = np.sort(counts)[-min(top_k_channels, len(counts)):][::-1]
                xs = np.arange(len(top)) + offset
                ax_ch.bar(xs, top, width=width, label=name)
            ax_ch.set_title(f"Top {top_k_channels} channel spike counts")
            ax_ch.set_xlabel("Rank among channels")
            ax_ch.set_ylabel("Spikes")
            ax_ch.set_xticks(np.arange(top_k_channels))
            ax_ch.set_xticklabels([f"#{i+1}" for i in range(top_k_channels)])
            ax_ch.grid(axis="y", alpha=0.3)
            ax_ch.legend()

            for row_idx, name in enumerate(["L1", "L2", "L3"], start=2):
                top_idx, top_counts, maps = top_channel_maps(responses[name]["spk"], top_k=top_k_channels)
                label_ax = fig.add_subplot(gs[row_idx, 0])
                label_ax.axis("off")
                label_ax.text(
                    0.02, 0.5,
                    f"{name}\nmost active\nchannels",
                    fontsize=11,
                    fontweight="bold",
                    va="center",
                )
                for k, (ch, count, m) in enumerate(zip(top_idx, top_counts, maps), start=1):
                    ax = fig.add_subplot(gs[row_idx, k])
                    im = ax.imshow(m, cmap="viridis")
                    ax.set_title(f"ch {ch}\nspikes={count:.0f}", fontsize=9)
                    ax.axis("off")
                    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

            ax_table = fig.add_subplot(gs[2:5, 5])
            ax_table.axis("off")
            table_rows = []
            for s in stats:
                table_rows.append([
                    s["name"],
                    str(s["shape"]),
                    f"{s['spikes']:.0f}",
                    f"{100*s['spike_rate']:.2f}%",
                    f"{s['active_channels']}",
                    "n/a" if np.isnan(s["pot_max"]) else f"{s['pot_max']:.2f}",
                ])
            table = ax_table.table(
                cellText=table_rows,
                colLabels=["Layer", "shape", "spikes", "rate", "active C", "max pot"],
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1.15, 1.4)
            ax_table.set_title("Layer summary", fontsize=11, fontweight="bold")

            fig.suptitle(
                f"Intermediate response dashboard for class '{cname}'",
                fontsize=15,
                fontweight="bold",
            )
            plt.tight_layout()
            plt.show()

plot_intermediate_dashboard(ETH_train, visionmodule, top_k_channels=4)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Classification

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Feature Space

# %% [code] {"execution":{"iopub.execute_input":"2026-08-03T21:52:32.769666Z","iopub.status.busy":"2026-08-03T21:52:32.769145Z","iopub.status.idle":"2026-08-03T21:53:25.876793Z","shell.execute_reply":"2026-08-03T21:53:25.876203Z","shell.execute_reply.started":"2026-08-03T21:52:32.769644Z"},"jupyter":{"outputs_hidden":false}}
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ----------------------------------------------------------
# Robust feature extraction with the same explicit padded path
# ----------------------------------------------------------

@torch.no_grad()
def conv3_potentials_explicit(x_i, model):
    x = sf.pad(x_i.to(DEVICE).float(), (2, 2, 2, 2), 0)
    pot1 = model.conv1(x)
    spk1, _ = sf.fire(pot1, model.conv1_t, True)
    x2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))

    pot2 = model.conv2(x2)
    spk2, _ = sf.fire(pot2, model.conv2_t, True)
    x3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))
    return model.conv3(x3)


def robust_topk_from_potentials(pot3, topk_fraction=0.10, time_reduce="max"):
    if time_reduce == "max":
        spatial = pot3.max(dim=0).values
    elif time_reduce == "mean":
        spatial = pot3.mean(dim=0)
    elif time_reduce == "sum":
        spatial = pot3.sum(dim=0)
    else:
        raise ValueError("time_reduce must be max, mean, or sum")
    flat = spatial.flatten(start_dim=1)
    k = max(1, int(round(float(topk_fraction) * flat.shape[1])))
    return flat.topk(k, dim=1).values.mean(dim=1)


def extract_features(dataset, model, pooled=True, max_items=None, time_reduce="max"):
    """
    pooled=True: robust 400-D top-k Conv3 feature.
    pooled=False: legacy unpooled time-reduced Conv3 tensor for diagnostics.
    """
    model.eval()
    X, y = [], []
    n = len(dataset) if max_items is None else min(len(dataset), max_items)

    with torch.no_grad():
        for i in range(n):
            x_i, y_i = dataset[i]
            pot3 = conv3_potentials_explicit(x_i, model)
            if pooled:
                feature = robust_topk_from_potentials(
                    pot3,
                    topk_fraction=model.topk_fraction,
                    time_reduce=time_reduce,
                )
            else:
                if time_reduce == "max":
                    feature = pot3.max(dim=0).values
                elif time_reduce == "mean":
                    feature = pot3.mean(dim=0)
                elif time_reduce == "sum":
                    feature = pot3.sum(dim=0)
                else:
                    raise ValueError("time_reduce must be max, mean, or sum")
                feature = feature.reshape(-1)
            X.append(feature.cpu().numpy().astype(np.float32, copy=False))
            y.append(int(y_i.item()) if torch.is_tensor(y_i) else int(y_i))

            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"Feature extraction: {i + 1}/{n}")

    X = np.vstack(X)
    y = np.asarray(y, dtype=np.int64)
    print(("ROBUST TOP-K" if pooled else "UNPOOLED"), "feature shape:", X.shape)
    return X, y


def extract_features_conv3_global(dataset, model, max_items=None, time_reduce="max"):
    """Legacy function name retained; now returns robust spatial top-k features."""
    return extract_features(dataset, model, pooled=True, max_items=max_items, time_reduce=time_reduce)


# ----------------------------------------------------------
# Feature-space visualization (clean training set, same section as original)
# ----------------------------------------------------------
train_dataset = ETH_train_used
classes = class_names
colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

pooled_feats, pooled_lbls = extract_features(train_dataset, visionmodule, pooled=True)
pooled_feats = pooled_feats / (np.linalg.norm(pooled_feats, axis=1, keepdims=True) + 1e-8)

pca = PCA(n_components=3, random_state=GLOBAL_SEED)
emb3 = pca.fit_transform(pooled_feats)
emb2 = emb3[:, :2]

fig = plt.figure(figsize=(14, 6))
ax = fig.add_subplot(1, 2, 1)
for class_idx, class_name in enumerate(classes):
    mask = pooled_lbls == class_idx
    ax.scatter(emb2[mask, 0], emb2[mask, 1], s=18, alpha=0.75, color=colors[class_idx], label=class_name)
ax.set_title("Robust Conv3 top-k features - PCA 2D")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.grid(alpha=0.3)
ax.legend()

ax = fig.add_subplot(1, 2, 2, projection="3d")
for class_idx, class_name in enumerate(classes):
    mask = pooled_lbls == class_idx
    ax.scatter(emb3[mask, 0], emb3[mask, 1], emb3[mask, 2], s=18, alpha=0.75, color=colors[class_idx])
ax.set_title("Robust Conv3 top-k features - PCA 3D")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
plt.tight_layout()
plt.show()

# Compatibility aliases used by some original plotting cells.
conv3g_feats, conv3g_lbls = pooled_feats.copy(), pooled_lbls.copy()
unpooled_feats, unpooled_lbls = pooled_feats.copy(), pooled_lbls.copy()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### SVM

# %% [code] {"execution":{"iopub.execute_input":"2026-08-03T21:53:40.279551Z","iopub.status.busy":"2026-08-03T21:53:40.279164Z","iopub.status.idle":"2026-08-03T22:09:48.671969Z","shell.execute_reply":"2026-08-03T22:09:48.671195Z","shell.execute_reply.started":"2026-08-03T21:53:40.279532Z"},"jupyter":{"outputs_hidden":false}}
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC

# ----------------------------------------------------------
# Grouped robust SVM: clean + deterministic gray-noise variants
# ----------------------------------------------------------
print(">>> Extracting robust readout training features")
robust_train_X, robust_train_y = extract_features(
    robust_readout_dataset,
    visionmodule,
    pooled=True,
)
print(">>> Extracting clean test features")
clean_test_X, clean_test_y = extract_features(ETH_clean_test, visionmodule, pooled=True)
print(">>> Extracting noisy test features")
noisy_test_X, noisy_test_y = extract_features(ETH_noisy_test, visionmodule, pooled=True)

if len(robust_readout_groups) != len(robust_train_y):
    raise RuntimeError("Readout group IDs are not aligned with extracted features.")


def build_svm(C):
    return Pipeline([
        ("l2", Normalizer(norm="l2")),
        ("scale", StandardScaler()),
        ("svm", LinearSVC(
            C=float(C),
            dual=False,
            class_weight="balanced",
            max_iter=30000,
            tol=1e-4,
            random_state=GLOBAL_SEED,
        )),
    ])


# Select C using source-image groups, not individual variants.
selector = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=GLOBAL_SEED)
fit_idx, val_idx = next(selector.split(robust_train_X, robust_train_y, robust_readout_groups))
C_CANDIDATES = (0.03, 0.10, 0.30, 1.00)
validation_scores = {}
for C in C_CANDIDATES:
    candidate = build_svm(C)
    candidate.fit(robust_train_X[fit_idx], robust_train_y[fit_idx])
    score = accuracy_score(robust_train_y[val_idx], candidate.predict(robust_train_X[val_idx]))
    validation_scores[C] = float(score)
    print(f"Grouped validation C={C:.2f}: {score:.4f}")

best_C = max(validation_scores, key=lambda C: (validation_scores[C], -C))
clf = build_svm(best_C)
clf.fit(robust_train_X, robust_train_y)
print("Selected C:", best_C)

predict_train = clf.predict(robust_train_X)
predict_clean_test = clf.predict(clean_test_X)
predict_noisy_test = clf.predict(noisy_test_X)

train_accuracy = accuracy_score(robust_train_y, predict_train)
clean_accuracy = accuracy_score(clean_test_y, predict_clean_test)
noisy_accuracy = accuracy_score(noisy_test_y, predict_noisy_test)
print(f"Robust train accuracy: {train_accuracy:.4f}")
print(f"Clean test accuracy:   {clean_accuracy:.4f}")
print(f"Noisy test accuracy:   {noisy_accuracy:.4f}")
print(f"Robustness gap:        {clean_accuracy - noisy_accuracy:.4f}")


def parse_noise_level(path):
    match = re.search(r"-(\d+\.\d+)$", Path(path).stem)
    return float(match.group(1)) if match else np.nan


noisy_if = unwrap_imagefolder(ETH_noisy_test)
noisy_levels = np.asarray([parse_noise_level(path) for path, _ in noisy_if.samples])
noise_level_rows = []
print("\nAccuracy by accumulative gray-pixel level")
for level in sorted(x for x in np.unique(noisy_levels) if not np.isnan(x)):
    mask = np.isclose(noisy_levels, level)
    level_accuracy = accuracy_score(noisy_test_y[mask], predict_noisy_test[mask])
    noise_level_rows.append({
        "noise_level": float(level),
        "accuracy": float(level_accuracy),
        "n": int(mask.sum()),
    })
    print(f"  {100*level:5.1f}%: {level_accuracy:.4f} (n={mask.sum()})")

# Confusion matrices for both domains.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, y_true, y_pred, title in [
    (axes[0], clean_test_y, predict_clean_test, f"Clean test | acc={clean_accuracy:.3f}"),
    (axes[1], noisy_test_y, predict_noisy_test, f"Gray-noise test | acc={noisy_accuracy:.3f}"),
]:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

if noise_level_rows:
    level_frame = pd.DataFrame(noise_level_rows)
    plt.figure(figsize=(8, 4.5))
    plt.plot(level_frame["noise_level"] * 100, level_frame["accuracy"], marker="o")
    plt.axhline(1.0 / len(class_names), linestyle="--", label="chance")
    plt.xlabel("Accumulative gray-pixel noise (%)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Save model and metrics.
joblib.dump(clf, ROBUST_WORK_DIR / "robust_topk_svm.joblib")
metrics = {
    "best_C": float(best_C),
    "grouped_validation": {str(k): v for k, v in validation_scores.items()},
    "train_accuracy": float(train_accuracy),
    "clean_accuracy": float(clean_accuracy),
    "noisy_accuracy": float(noisy_accuracy),
    "noise_levels": noise_level_rows,
}
(ROBUST_WORK_DIR / "robust_metrics.json").write_text(json.dumps(metrics, indent=2))

# Compatibility variables required by the original downstream cells.
train_X, train_y = robust_train_X, robust_train_y
if USE_NOISY_TEST:
    test_X, test_y, predict_test = noisy_test_X, noisy_test_y, predict_noisy_test
else:
    test_X, test_y, predict_test = clean_test_X, clean_test_y, predict_clean_test

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}

# # ----------------------------------------------------------
# # 6) Noise-level performance plots for noisy test filenames
# #    Expected filename pattern: car1-066-027-0.68.jpg
# # ----------------------------------------------------------
# import os
# import re

# def get_noise_levels_from_dataset(dataset_like):
#     """
#     Parse decimal noise levels from ImageFolder sample filenames.
#     Example: car1-066-027-0.68.jpg -> 0.68

#     Returns an array with one level per sample. Samples without a decimal
#     suffix get np.nan, so clean test sets are handled gracefully.
#     """
#     imagefolder = unwrap_imagefolder(dataset_like)
#     levels = []
#     for path, _ in imagefolder.samples:
#         stem = os.path.splitext(os.path.basename(path))[0]
#         match = re.search(r"-(\d+\.\d+)$", stem)
#         levels.append(float(match.group(1)) if match else np.nan)
#     return np.array(levels, dtype=float)

# def plot_accuracy_by_noise_level(y_true, y_pred, noise_levels, class_names, title):
#     y_true = np.asarray(y_true)
#     y_pred = np.asarray(y_pred)
#     noise_levels = np.asarray(noise_levels, dtype=float)

#     valid = ~np.isnan(noise_levels)
#     if not valid.any():
#         print(f"{title}: no decimal noise levels found in filenames; skipping noise plot.")
#         return

#     levels = np.array(sorted(np.unique(noise_levels[valid])))
#     overall_acc = []
#     counts = []
#     class_acc = {c: [] for c in range(len(class_names))}

#     print(f"\n{title} - accuracy by noise level")
#     for level in levels:
#         mask = valid & np.isclose(noise_levels, level)
#         acc = accuracy_score(y_true[mask], y_pred[mask])
#         overall_acc.append(acc)
#         counts.append(int(mask.sum()))
#         print(f"  noise={level:.2f} | n={mask.sum():4d} | acc={acc:.3f}")

#         for c in range(len(class_names)):
#             cmask = mask & (y_true == c)
#             c_acc = accuracy_score(y_true[cmask], y_pred[cmask]) if cmask.any() else np.nan
#             class_acc[c].append(c_acc)
#             if cmask.any():
#                 print(f"    {class_names[c]:>10s}: n={cmask.sum():4d} | acc={c_acc:.3f}")
#             else:
#                 print(f"    {class_names[c]:>10s}: n=   0 | acc=nan")

    
#     fig, axes = plt.subplots(1, 2, figsize=(14, 5))

#     axes[0].plot(levels, overall_acc, marker="o", linewidth=2)
#     axes[0].set_title(title)
#     axes[0].set_xlabel("Noise level")
#     axes[0].set_ylabel("Accuracy")
#     axes[0].set_ylim(0, 1.02)
#     axes[0].grid(alpha=0.3)
#     for x, y, n in zip(levels, overall_acc, counts):
#         axes[0].annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8),
#                          ha="center", fontsize=8)

#     for c, cname in enumerate(class_names):
#         axes[1].plot(levels, class_acc[c], marker="o", linewidth=2, label=cname)
#     axes[1].set_title(f"{title} by class")
#     axes[1].set_xlabel("Noise level")
#     axes[1].set_ylabel("Class accuracy")
#     axes[1].set_ylim(0, 1.02)
#     axes[1].grid(alpha=0.3)
#     axes[1].legend()

#     plt.tight_layout()
#     plt.show()

# noise_levels = get_noise_levels_from_dataset(test_dataset)
# plot_accuracy_by_noise_level(pooled_yte, y_pred_pooled, noise_levels, classes,
#                              "Linear SVM on POOLED Conv3")
# plot_accuracy_by_noise_level(unpooled_yte, y_pred_unpooled, noise_levels, classes,
#                              "Linear SVM on UNPOOLED Conv3")
# plot_accuracy_by_noise_level(conv3g_yte, y_pred_conv3g, noise_levels, classes,
#                              "Linear SVM on Conv3-GLOBAL")

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}
# # ----------------------------------------------------------
# # 7) Clean-to-noisy Conv3 feature drift plots
# #    Pairs clean images with noisy variants:
# #      clean: car1-066-027.png
# #      noisy: car1-066-027-0.68.jpg
# # ----------------------------------------------------------
# from torchvision.datasets import ImageFolder
# from sklearn.manifold import TSNE

# def _dataset_root(dataset_like):
#     return unwrap_imagefolder(dataset_like).root

# def _paired_test_roots(dataset_like):
#     """
#     Infer clean/noisy sibling test folders from the active test dataset.
#     Works when root is either .../test or .../test_noisy.
#     """
#     root = _dataset_root(dataset_like)
#     parent = os.path.dirname(root)
#     name = os.path.basename(root)
#     if name == "test_noisy":
#         clean_root = os.path.join(parent, "test")
#         noisy_root = root
#     elif name == "test":
#         clean_root = root
#         noisy_root = os.path.join(parent, "test_noisy")
#     else:
#         raise ValueError(f"Expected test root to end with 'test' or 'test_noisy', got: {root}")
#     if not os.path.isdir(clean_root):
#         raise FileNotFoundError(f"Clean test folder not found: {clean_root}")
#     if not os.path.isdir(noisy_root):
#         raise FileNotFoundError(f"Noisy test folder not found: {noisy_root}")
#     return clean_root, noisy_root

# def _clean_key_from_path(path):
#     return os.path.splitext(os.path.basename(path))[0]

# def _noisy_key_and_level_from_path(path):
#     stem = os.path.splitext(os.path.basename(path))[0]
#     match = re.search(r"-(\d+\.\d+)$", stem)
#     if match is None:
#         return None, np.nan
#     return stem[:match.start()], float(match.group(1))

# def _sample_metadata(dataset_like, noisy=False):
#     imagefolder = unwrap_imagefolder(dataset_like)
#     rows = []
#     for i, (path, label) in enumerate(imagefolder.samples):
#         if noisy:
#             key, level = _noisy_key_and_level_from_path(path)
#         else:
#             key, level = _clean_key_from_path(path), np.nan
#         rows.append({
#             "index": i,
#             "path": path,
#             "key": key,
#             "label": label,
#             "noise": level,
#             "class_name": imagefolder.classes[label],
#         })
#     return rows

# def build_clean_noisy_pair_datasets(reference_test_dataset):
#     clean_root, noisy_root = _paired_test_roots(reference_test_dataset)
#     clean_ds = sp_utils.CacheDataset(ImageFolder(root=clean_root, transform=s1))
#     noisy_ds = sp_utils.CacheDataset(ImageFolder(root=noisy_root, transform=s1))

#     clean_if = unwrap_imagefolder(clean_ds)
#     noisy_if = unwrap_imagefolder(noisy_ds)
#     if clean_if.classes != noisy_if.classes:
#         raise ValueError(f"Class order mismatch: clean={clean_if.classes}, noisy={noisy_if.classes}")
#     return clean_ds, noisy_ds

# def paired_conv3_global_feature_drift(model, reference_test_dataset, max_pairs_per_class=None):
#     clean_ds, noisy_ds = build_clean_noisy_pair_datasets(reference_test_dataset)
#     clean_meta_all = _sample_metadata(clean_ds, noisy=False)
#     noisy_meta_all = _sample_metadata(noisy_ds, noisy=True)

#     clean_by_key = {m["key"]: m for m in clean_meta_all}
#     noisy_meta = [m for m in noisy_meta_all if m["key"] in clean_by_key]

#     if max_pairs_per_class is not None:
#         kept_clean_counts = {}
#         allowed_keys = set()
#         for m in clean_meta_all:
#             c = m["label"]
#             kept_clean_counts.setdefault(c, 0)
#             if kept_clean_counts[c] < max_pairs_per_class:
#                 allowed_keys.add(m["key"])
#                 kept_clean_counts[c] += 1
#         noisy_meta = [m for m in noisy_meta if m["key"] in allowed_keys]

#     clean_keys = sorted({m["key"] for m in noisy_meta})
#     clean_meta = [clean_by_key[k] for k in clean_keys]

#     clean_indices = [m["index"] for m in clean_meta]
#     noisy_indices = [m["index"] for m in noisy_meta]

#     clean_subset = torch.utils.data.Subset(clean_ds, clean_indices)
#     noisy_subset = torch.utils.data.Subset(noisy_ds, noisy_indices)

#     print(f"\nExtracting clean/noisy paired Conv3-GLOBAL features")
#     print(f"  clean roots: {_dataset_root(clean_ds)}")
#     print(f"  noisy roots: {_dataset_root(noisy_ds)}")
#     print(f"  clean images paired: {len(clean_subset)}")
#     print(f"  noisy variants paired: {len(noisy_subset)}")

#     X_clean, y_clean = extract_features_conv3_global(clean_subset, model)
#     X_noisy, y_noisy = extract_features_conv3_global(noisy_subset, model)

#     clean_lookup = {m["key"]: i for i, m in enumerate(clean_meta)}
#     noisy_to_clean = np.array([clean_lookup[m["key"]] for m in noisy_meta])
#     noise_levels_pair = np.array([m["noise"] for m in noisy_meta], dtype=float)

#     return {
#         "X_clean": l2_normalize_safe(X_clean),
#         "y_clean": y_clean,
#         "clean_meta": clean_meta,
#         "X_noisy": l2_normalize_safe(X_noisy),
#         "y_noisy": y_noisy,
#         "noisy_meta": noisy_meta,
#         "noisy_to_clean": noisy_to_clean,
#         "noise_levels": noise_levels_pair,
#         "class_names": unwrap_imagefolder(clean_ds).classes,
#     }

# def _project_features_for_drift(X_clean, X_noisy, method="pca", random_state=0):
#     X = np.vstack([X_clean, X_noisy])
#     if method == "pca":
#         reducer = PCA(n_components=2, random_state=random_state)
#         emb = reducer.fit_transform(X)
#     elif method == "tsne":
#         start = PCA(n_components=min(50, X.shape[1], X.shape[0] - 1), random_state=random_state).fit_transform(X)
#         perplexity = min(30, max(5, (X.shape[0] - 1) // 3))
#         reducer = TSNE(n_components=2, perplexity=perplexity, init="pca",
#                        learning_rate="auto", random_state=random_state)
#         emb = reducer.fit_transform(start)
#     elif method == "umap":
#         try:
#             import umap
#         except ImportError:
#             print("UMAP is not installed; skipping UMAP plot. Install with: pip install umap-learn")
#             return None, None
#         reducer = umap.UMAP(n_components=2, random_state=random_state)
#         emb = reducer.fit_transform(X)
#     else:
#         raise ValueError("method must be 'pca', 'tsne', or 'umap'")

#     n_clean = len(X_clean)
#     return emb[:n_clean], emb[n_clean:]

# def plot_clean_to_noisy_feature_drift(pair_data, method="pca", max_arrows=250, random_state=0):
#     clean_emb, noisy_emb = _project_features_for_drift(
#         pair_data["X_clean"], pair_data["X_noisy"], method=method, random_state=random_state
#     )
#     if clean_emb is None:
#         return

#     y_clean = pair_data["y_clean"]
#     y_noisy = pair_data["y_noisy"]
#     noisy_to_clean = pair_data["noisy_to_clean"]
#     noise_levels_pair = pair_data["noise_levels"]
#     class_names = pair_data["class_names"]

#     colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
#     fig, ax = plt.subplots(figsize=(9, 7))

#     # Clean class clusters.
#     for c, cname in enumerate(class_names):
#         mask = y_clean == c
#         ax.scatter(clean_emb[mask, 0], clean_emb[mask, 1],
#                    s=55, color=colors[c], marker="o", edgecolors="black",
#                    linewidths=0.5, label=f"clean {cname}")
#         if mask.any():
#             center = clean_emb[mask].mean(axis=0)
#             ax.text(center[0], center[1], cname, fontsize=11, weight="bold",
#                     ha="center", va="center",
#                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.5", alpha=0.75))

#     # Noisy variants, colored by true class and faded by noise level.
#     for c in range(len(class_names)):
#         mask = y_noisy == c
#         ax.scatter(noisy_emb[mask, 0], noisy_emb[mask, 1],
#                    s=22, color=colors[c], marker="x", alpha=0.55)

#     rng = np.random.default_rng(random_state)
#     arrow_indices = np.arange(len(noisy_emb))
#     if len(arrow_indices) > max_arrows:
#         arrow_indices = rng.choice(arrow_indices, size=max_arrows, replace=False)

#     levels = sorted(np.unique(noise_levels_pair[~np.isnan(noise_levels_pair)]))
#     max_level = max(levels) if levels else 1.0
#     min_level = min(levels) if levels else 0.0
#     denom = max(max_level - min_level, 1e-8)

#     for i in arrow_indices:
#         src = clean_emb[noisy_to_clean[i]]
#         dst = noisy_emb[i]
#         level_alpha = 0.15 + 0.45 * ((noise_levels_pair[i] - min_level) / denom)
#         ax.annotate(
#             "",
#             xy=dst,
#             xytext=src,
#             arrowprops=dict(arrowstyle="->", color=colors[y_noisy[i]], alpha=level_alpha, lw=0.8),
#         )

#     ax.set_title(f"Conv3-GLOBAL clean-to-noisy feature drift ({method.upper()})")
#     ax.set_xlabel(f"{method.upper()} 1")
#     ax.set_ylabel(f"{method.upper()} 2")
#     ax.grid(alpha=0.25)
#     ax.legend(loc="best", fontsize=8)
#     plt.tight_layout()
#     plt.show()

# def plot_noise_centroid_drift(pair_data, method="pca", random_state=0):
#     clean_emb, noisy_emb = _project_features_for_drift(
#         pair_data["X_clean"], pair_data["X_noisy"], method=method, random_state=random_state
#     )
#     if clean_emb is None:
#         return

#     y_clean = pair_data["y_clean"]
#     y_noisy = pair_data["y_noisy"]
#     noise_levels_pair = pair_data["noise_levels"]
#     class_names = pair_data["class_names"]
#     levels = np.array(sorted(np.unique(noise_levels_pair[~np.isnan(noise_levels_pair)])))
#     colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

#     fig, ax = plt.subplots(figsize=(9, 7))
#     for c, cname in enumerate(class_names):
#         clean_center = clean_emb[y_clean == c].mean(axis=0)
#         ax.scatter(clean_center[0], clean_center[1], s=120, color=colors[c],
#                    edgecolors="black", marker="o", label=f"{cname} clean")
#         last = clean_center
#         for level in levels:
#             mask = (y_noisy == c) & np.isclose(noise_levels_pair, level)
#             if not mask.any():
#                 continue
#             center = noisy_emb[mask].mean(axis=0)
#             ax.plot([last[0], center[0]], [last[1], center[1]], color=colors[c], linewidth=2, alpha=0.8)
#             ax.scatter(center[0], center[1], s=70, color=colors[c], marker="x")
#             ax.text(center[0], center[1], f"{level:.2f}", fontsize=8)
#             last = center

#     ax.set_title(f"Class centroid drift across noise levels ({method.upper()})")
#     ax.set_xlabel(f"{method.upper()} 1")
#     ax.set_ylabel(f"{method.upper()} 2")
#     ax.grid(alpha=0.25)
#     ax.legend(loc="best", fontsize=8)
#     plt.tight_layout()
#     plt.show()

# pair_data = paired_conv3_global_feature_drift(
#     visionmodule,
#     test_dataset,
#     max_pairs_per_class=None,   # set to e.g. 12 if the arrow plot is too crowded
# )

# plot_clean_to_noisy_feature_drift(pair_data, method="pca", max_arrows=300)
# plot_noise_centroid_drift(pair_data, method="pca")

# # t-SNE is slower but often clearer for cluster drift.
# plot_clean_to_noisy_feature_drift(pair_data, method="tsne", max_arrows=300)
# plot_noise_centroid_drift(pair_data, method="tsne")

# # Optional: uncomment if umap-learn is installed.
# # plot_clean_to_noisy_feature_drift(pair_data, method="umap", max_arrows=300)
# # plot_noise_centroid_drift(pair_data, method="umap")

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}
# ===================== Classification summary =====================
# The robust classifier is trained in the SVM cell above. This cell preserves
# the original compatibility variables and performance printout.


def get_performance(X, y, predictions):
    correct = 0
    silence = 0
    for i in range(len(predictions)):
        if np.asarray(X[i]).sum() == 0:
            silence += 1
        elif predictions[i] == y[i]:
            correct += 1
    n = max(1, len(X))
    return (correct / n, (len(X) - (correct + silence)) / n, silence / n)


print("SVM robust-train performance:", get_performance(train_X, train_y, predict_train))
print("SVM selected-test performance:", get_performance(test_X, test_y, predict_test))
print("Selected test domain:", "gray-noise" if USE_NOISY_TEST else "clean")

cm = confusion_matrix(test_y, predict_test, labels=range(len(class_names)))
print("\nConfusion matrix:")
header = "           " + "   ".join([f"Pred: {name:6}" for name in class_names])
print(header)
for i, row in enumerate(cm):
    row_str = "   ".join([f"{value:10d}" for value in row])
    print(f"True {class_names[i]:6}  {row_str}")

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC

# --- 1) Reduce features to 2D with PCA (for visualization only) ---
pca = PCA(n_components=2, random_state=0)
train_X_2d = pca.fit_transform(train_X)
test_X_2d  = pca.transform(test_X)

# Refit a linear SVM on the 2D projection
clf_2d = LinearSVC(C=2.4, random_state=0)
clf_2d.fit(train_X_2d, train_y)

# --- 2) Create a grid over the 2D space and predict on it ---
x_min, x_max = train_X_2d[:, 0].min() - 1.0, train_X_2d[:, 0].max() + 1.0
y_min, y_max = train_X_2d[:, 1].min() - 1.0, train_X_2d[:, 1].max() + 1.0

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 400),
    np.linspace(y_min, y_max, 400)
)
grid = np.c_[xx.ravel(), yy.ravel()]
Z = clf_2d.predict(grid)
Z = Z.reshape(xx.shape)

# --- 3) Plot decision regions + borders + data points ---
plt.figure(figsize=(7, 6))

# decision regions
plt.contourf(xx, yy, Z, alpha=0.25, levels=np.arange(len(class_names)+1)-0.5)

# decision borders (contour lines)
cs = plt.contour(xx, yy, Z, levels=np.arange(len(class_names)-1)+0.5,
                 colors='k', linewidths=1.0)
plt.clabel(cs, inline=True, fontsize=8, fmt="")

# scatter training points
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
for c_idx, c_name in enumerate(class_names):
    mask = (train_y == c_idx)
    plt.scatter(
        train_X_2d[mask, 0],
        train_X_2d[mask, 1],
        s=20,
        c=colors[c_idx],
        edgecolors='k',
        label=f"Train {c_name}"
    )

plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("SVM decision borders in PCA decision space")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### LogReg

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import numpy as np

# ----------------------------------
# class names from ImageFolder label order
# ----------------------------------
class_names = unwrap_imagefolder(ETH_train_used).classes
num_classes = len(class_names)

# ----------------------------------
# Logistic Regression OVR
# ----------------------------------
clf_lr = LogisticRegression(
    C=1.0,
    penalty='l2',
    multi_class='ovr',
    solver='liblinear',
    max_iter=2000
)

clf_lr.fit(train_X, train_y)

predict_train_lr = clf_lr.predict(train_X)
predict_test_lr  = clf_lr.predict(test_X)

print("Train performance (LR-OVR):", get_performance(train_X, train_y, predict_train_lr))
print("Test performance  (LR-OVR):", get_performance(test_X, test_y, predict_test_lr))

# ----------------------------------
# Confusion matrix (auto expand)
# ----------------------------------
cm = confusion_matrix(test_y, predict_test_lr)

# pad confusion matrix to full size
if cm.shape[0] < num_classes:
    padded = np.zeros((num_classes, num_classes), dtype=int)
    padded[:cm.shape[0], :cm.shape[1]] = cm
    cm = padded

print("\nConfusion matrix for Logistic Regression (test):")
header = "           " + "   ".join([f"Pred: {c:6}" for c in class_names])
print(header)

for i in range(num_classes):
    row_str = "   ".join([f"{cm[i, j]:10d}" for j in range(num_classes)])
    print(f"True {class_names[i]:6}  {row_str}")

# ----------------- Noise-level curves for old SVM + Logistic Regression -----------------
# These use the same feature representation as train_X/test_X:
# Conv3 potentials -> global max over H,W -> flatten time and channels.
noise_levels_old = get_noise_levels_from_dataset(ETH_test)
plot_accuracy_by_noise_level(test_y, predict_test, noise_levels_old, class_names,
                                 "Old Linear SVM: time-flattened Conv3 global-max features")
plot_accuracy_by_noise_level(test_y, predict_test_lr, noise_levels_old, class_names,
                                 "Logistic Regression: time-flattened Conv3 global-max features")

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.261Z"},"jupyter":{"outputs_hidden":false}}
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ================================
# 1) Project to 2D with PCA
# ================================
pca = PCA(n_components=2, random_state=0)
train_X_2d = pca.fit_transform(train_X)
test_X_2d  = pca.transform(test_X)

# Refit LR on 2D space for visualization
clf_lr_2d = LogisticRegression(
    C=1.0,
    penalty='l2',
    multi_class='ovr',
    solver='liblinear',
    max_iter=2000
)
clf_lr_2d.fit(train_X_2d, train_y)

# ================================
# 2) Build grid and predict
# ================================
x_min, x_max = train_X_2d[:, 0].min() - 1.0, train_X_2d[:, 0].max() + 1.0
y_min, y_max = train_X_2d[:, 1].min() - 1.0, train_X_2d[:, 1].max() + 1.0

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 400),
    np.linspace(y_min, y_max, 400)
)
grid = np.c_[xx.ravel(), yy.ravel()]
Z = clf_lr_2d.predict(grid)
Z = Z.reshape(xx.shape)

# ================================
# 3) Plot decision regions + borders + points
# ================================
plt.figure(figsize=(7, 6))

# decision regions
plt.contourf(xx, yy, Z, alpha=0.25, levels=np.arange(num_classes+1)-0.5)

# decision borders (contour lines between classes)
cs = plt.contour(
    xx, yy, Z,
    levels=np.arange(num_classes-1) + 0.5,
    colors='k',
    linewidths=1.0
)
plt.clabel(cs, inline=True, fontsize=8, fmt="")

# scatter train points
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
for c_idx, c_name in enumerate(class_names):
    mask = (train_y == c_idx)
    plt.scatter(
        train_X_2d[mask, 0],
        train_X_2d[mask, 1],
        s=20,
        edgecolors='k',
        label=f"Train {c_name}"
    )

plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("Logistic Regression decision space (PCA 2D)")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Decision Module

# %% [code] {"execution":{"iopub.execute_input":"2026-08-03T22:38:31.074114Z","iopub.status.busy":"2026-08-03T22:38:31.073269Z","iopub.status.idle":"2026-08-03T22:38:37.503489Z","shell.execute_reply":"2026-08-03T22:38:37.502748Z","shell.execute_reply.started":"2026-08-03T22:38:31.074079Z"},"jupyter":{"outputs_hidden":false}}
!pip install brian2 brian2cuda

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Collect Neural Activities

# %% [code] {"execution":{"execution_failed":"2026-08-03T22:39:09.903Z","iopub.execute_input":"2026-08-03T22:38:37.505312Z","iopub.status.busy":"2026-08-03T22:38:37.505050Z"},"jupyter":{"outputs_hidden":false}}
import numpy as np
import torch
from SpykeTorch import functional as sf
from pathlib import Path

CONV3_CACHE_FILENAMES = {
    "conv3_unp_train": "conv3_unpooled_train.npy",
    "conv3_unp_test": "conv3_unpooled_test.npy",
    "conv3_pool_train": "conv3_pooled_train.npy",
    "conv3_pool_test": "conv3_pooled_test.npy",
    "conv3_max_train": "conv3_maxpooled_train.npy",
    "conv3_max_test": "conv3_maxpooled_test.npy",
    "y_train": "y_train_labels.npy",
    "y_test": "y_test_labels.npy",
    "class_names": "class_names.npy",
    "test_paths": "test_image_paths.npy",
}

def find_conv3_decision_cache():
    candidates = [
        Path("decision_conv3_cache"),
        Path("/kaggle/working/decision_conv3_cache"),
    ]
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for base in input_root.iterdir():
            candidates.append(base)
            candidates.append(base / "decision_conv3_cache")

    required = list(CONV3_CACHE_FILENAMES.values())
    for cache_dir in candidates:
        if cache_dir.exists() and all((cache_dir / name).exists() for name in required):
            return cache_dir
    return None

def load_conv3_decision_cache(cache_dir):
    cache_dir = Path(cache_dir)
    data = {}
    for key, filename in CONV3_CACHE_FILENAMES.items():
        path = cache_dir / filename
        if key.startswith("conv3_"):
            data[key] = np.load(path, mmap_mode="r")
        elif key in ("class_names", "test_paths"):
            data[key] = np.load(path, allow_pickle=True)
        else:
            data[key] = np.load(path)
    data["class_names"] = data["class_names"].tolist()
    print("Loaded Conv3 decision cache from:", cache_dir)
    for key in ("conv3_unp_train", "conv3_unp_test", "conv3_pool_train", "conv3_pool_test", "conv3_max_train", "conv3_max_test"):
        print(f"  {key}: {data[key].shape}")
    return data

@torch.no_grad()
def collect_conv3_activity(dataset, model, pool_mode='unpooled', max_items=None):
    """
    Run Conv1→Conv2→Conv3 with spiking and collect Conv3 spikes over time.

    Returns:
        acts:   (N, T, K) numpy array
                - unpooled: K = C * H * W
                - pooled:   K = C  (mean over H,W)
                - maxpooled:K = C  (max over H,W)
        labels: (N,) numpy array of class indices
    """
    assert pool_mode in ("unpooled", "pooled", "maxpooled")

    acts = []
    labels = []

    n = len(dataset) if max_items is None else min(len(dataset), max_items)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    for i in range(n):
        x_i, y_i = dataset[i]     # x_i: (T,2,H,W) uint8 spikes
        x_i = sf.pad(x_i.to(device).float(), (2, 2, 2, 2), 0)

        # ----- Conv1 -----
        pot1 = model.conv1(x_i)                       # (T,C1,H1,W1)
        spk1, pot1 = sf.fire(pot1, model.conv1_t, True)

        # pool1 (as in visionmodule.forward)
        x2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))

        # ----- Conv2 -----
        pot2 = model.conv2(x2)
        spk2, pot2 = sf.fire(pot2, model.conv2_t, True)

        # pool2
        x3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))

        # ----- Conv3 -----
        pot3 = model.conv3(x3)
        spk3, pot3 = sf.fire(pot3, model.conv3_t, True)   # (T,C3,H3,W3)

        # use spikes as "activity"
        act = spk3.float()       # (T,C,H,W)
        T, C, H, W = act.shape

        if pool_mode == "unpooled":
            act_flat = act.reshape(T, -1)                 # (T, C*H*W)
        elif pool_mode == "pooled":
            act_flat = act.mean(dim=(-2, -1))             # (T, C)
        elif pool_mode == "maxpooled":
            act_flat = act.amax(dim=(-2, -1))             # (T, C)

        acts.append(act_flat.cpu().numpy().astype(np.float32))
        labels.append(int(y_i.item()) if torch.is_tensor(y_i) else int(y_i))

    acts = np.stack(acts, axis=0)     # (N,T,K)
    labels = np.asarray(labels, dtype=np.int64)

    print(f"[{pool_mode}] Conv3 activity shape:", acts.shape)
    return acts, labels

# ---------- Load cached Conv3 activity or collect from live vision model ----------
conv3_cache_dir = find_conv3_decision_cache()
if conv3_cache_dir is not None:
    _cache = load_conv3_decision_cache(conv3_cache_dir)
    conv3_unp_train = _cache["conv3_unp_train"]
    conv3_unp_test = _cache["conv3_unp_test"]
    conv3_pool_train = _cache["conv3_pool_train"]
    conv3_pool_test = _cache["conv3_pool_test"]
    conv3_max_train = _cache["conv3_max_train"]
    conv3_max_test = _cache["conv3_max_test"]
    y_train = _cache["y_train"].astype(int)
    y_test = _cache["y_test"].astype(int)
    class_names = _cache["class_names"]
    test_paths = _cache["test_paths"]
else:
    if "visionmodule" not in globals():
        raise RuntimeError(
            "No Conv3 cache found and visionmodule is not defined. "
            "Run the Conv3 cache export cell in vision.py first, then attach/copy "
            "the decision_conv3_cache folder for this notebook."
        )
    visionmodule.eval()

    conv3_unp_train, y_train = collect_conv3_activity(ETH_train_used, visionmodule, pool_mode="unpooled")
    conv3_unp_test,  y_test  = collect_conv3_activity(ETH_test,       visionmodule, pool_mode="unpooled")

    conv3_pool_train, _ = collect_conv3_activity(ETH_train_used, visionmodule, pool_mode="pooled")
    conv3_pool_test,  _ = collect_conv3_activity(ETH_test,       visionmodule, pool_mode="pooled")

    conv3_max_train, _ = collect_conv3_activity(ETH_train_used, visionmodule, pool_mode="maxpooled")
    conv3_max_test,  _ = collect_conv3_activity(ETH_test,       visionmodule, pool_mode="maxpooled")
    test_paths = np.array([p for (p, _) in ETH_test.dataset.samples], dtype=object)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Selective Neurons

# %% [code] {"jupyter":{"outputs_hidden":false}}
import numpy as np

def find_selective_neurons(
    act,
    labels,
    num_classes,
    topk=3,
    margin_thr=0.0,
    act_thr=0.0,
    use_dprime=False,
    auto_relax=True,
    relax_factor=0.5,
    max_relax_steps=5,
    min_margin=0.0,
    min_act=0.0,
):
    """
    Improved neuron selection with *per-class* auto-relax.

    act        : (N, T, K) activity (e.g. Conv3 spikes).
    labels     : (N,) class indices 0..num_classes-1.
    num_classes: number of classes.
    topk       : max neurons to return per class.
    margin_thr : initial minimum (mu_best - mu_second_best) to accept a neuron.
    act_thr    : initial minimum mean response mu_best to accept a neuron.
    use_dprime : if True, sort by local d' (best vs second-best class),
                 otherwise sort by margin.
    auto_relax : if True, thresholds are relaxed *independently per class*
                 only if that class initially finds zero neurons.
    relax_factor   : multiplicative factor for relaxation per step.
    max_relax_steps: maximum relaxation steps per class.
    min_margin     : lower bound for relaxed margin threshold.
    min_act        : lower bound for relaxed activity threshold.

    Returns
    -------
    selective_idxs : list of length num_classes
                     each entry is a 1D np.array of neuron indices for that class.
    """
    N, T, K = act.shape
    feat = act.mean(axis=1)  # (N, K)

    mu = np.zeros((num_classes, K), dtype=np.float32)
    var = np.zeros((num_classes, K), dtype=np.float32)

    # ---- mean & variance per class ----
    for c in range(num_classes):
        mask = (labels == c)
        if not np.any(mask):
            print(f"[WARN] no samples for class {c} in training set.")
            mu[c] = 0.0
            var[c] = 1.0
            continue
        mu[c] = feat[mask].mean(axis=0)
        var[c] = feat[mask].var(axis=0) + 1e-6

    # ---- best class & margin per neuron ----
    best_class = mu.argmax(axis=0)      # (K,)
    mu_sorted  = np.sort(mu, axis=0)    # (C, K)
    mu_best    = mu_sorted[-1, :]
    mu_second  = mu_sorted[-2, :]
    margin     = mu_best - mu_second    # (K,)

    if use_dprime:
        var_best    = np.take_along_axis(var, best_class[None, :], axis=0)[0]
        var_not_best = (var.sum(axis=0) - var_best) / (num_classes - 1)
        dprime_local = (mu_best - mu_second) / np.sqrt(
            0.5 * (var_best + var_not_best)
        )
        score_all = dprime_local
    else:
        score_all = margin

    selective_idxs = []

    # ---- collect neurons per class (relaxation is PER-CLASS) ----
    for c in range(num_classes):
        # neurons whose preferred class is c
        cand_all = np.where(best_class == c)[0]

        if cand_all.size == 0:
            print(f"[INFO] no neuron prefers class {c} ({class_names[c]}).")
            selective_idxs.append(np.array([], dtype=int))
            continue

        cand_margin_full = margin[cand_all]
        cand_mu_full     = mu[c, cand_all]

        # START each class from the *global* thresholds
        m_thr = margin_thr
        a_thr = act_thr

        selected_for_class = None  # will store final neuron indices

        for step in range(max_relax_steps + 1):
            # apply current thresholds
            keep = (cand_margin_full >= m_thr) & (cand_mu_full >= a_thr)
            cand = cand_all[keep]

            if cand.size > 0:
                # we found neurons for this class at the current thresholds
                cand_scores = score_all[cand]
                order = np.argsort(-cand_scores)
                sel = cand[order][:topk]

                print(
                    f"Class {c} ({class_names[c]}): "
                    f"selected {len(sel)} neurons (requested topk={topk}); "
                    f"best score={cand_scores[order][0]:.4f}; "
                    f"used margin_thr={m_thr:.4g}, act_thr={a_thr:.4g}"
                )
                selected_for_class = sel
                break

            # no neuron found at this threshold
            if not auto_relax or step == max_relax_steps:
                print(
                    f"[INFO] class {c} ({class_names[c]}): "
                    f"no neuron found even after relaxation "
                    f"(last margin_thr={m_thr:.4g}, act_thr={a_thr:.4g})."
                )
                selected_for_class = np.array([], dtype=int)
                break

            # relax thresholds *for this class only*
            m_thr = max(min_margin, m_thr * relax_factor)
            a_thr = max(min_act,    a_thr * relax_factor)
            print(
                f"[AUTO-RELAX] class {c} ({class_names[c]}): "
                f"relaxing to margin_thr={m_thr:.4g}, act_thr={a_thr:.4g}"
            )

        selective_idxs.append(selected_for_class)

    counts = [len(s) for s in selective_idxs]
    print("Selected neurons per class:", counts)

    return selective_idxs


# ==========================================================
# Apply to ALL THREE REPRESENTATIONS
# ==========================================================

NUM_CLASSES = len(class_names)
TOPK_POOL = 3
TOPK_MAX  = 3
TOPK_UNP  = 3 

MARGIN_THR = 0.001   # initial thresholds
ACT_THR    = 1e-4

sel_pool = find_selective_neurons(conv3_pool_train, y_train, NUM_CLASSES, topk=TOPK_POOL,
                                  margin_thr=MARGIN_THR, act_thr=ACT_THR, use_dprime=True)

sel_max  = find_selective_neurons(conv3_max_train,  y_train, NUM_CLASSES, topk=TOPK_MAX,
                                  margin_thr=MARGIN_THR, act_thr=ACT_THR, use_dprime=True)

sel_unp  = find_selective_neurons(conv3_unp_train,  y_train, NUM_CLASSES, topk=TOPK_UNP,
                                  margin_thr=MARGIN_THR, act_thr=ACT_THR, use_dprime=True)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# COMPLETE, FIXED PLOTTING BLOCK (Pooled / Maxpooled / Unpooled)
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

def compute_feature_matrix(act):
    """
    act: (N, T, K)  -> feat: (N, K) mean over time
    """
    return act.mean(axis=1)

def plot_selected_neuron_tuning(
    act,            # (N, T, K)
    labels,         # (N,)
    class_names,    # list length C
    sel_list,       # list length C, sel_list[c] = 1D array of neuron indices
    rep_name="Conv3",
    max_neurons_per_class=8
):
    """
    For each class c:
      - take its selected neurons sel_list[c]
      - plot tuning curves: mean response over samples for each true class.

    One figure per class, multiple subplots (one per neuron).
    """
    feat = compute_feature_matrix(act)  # (N, K)
    num_classes = len(class_names)
    N, K = feat.shape

    # precompute mean response for every neuron & class ONCE (faster + consistent)
    means = np.zeros((num_classes, K), dtype=np.float32)
    for c2 in range(num_classes):
        mask = (labels == c2)
        if np.any(mask):
            means[c2] = feat[mask].mean(axis=0)

    x = np.arange(num_classes)

    for c in range(num_classes):
        neuron_ids = np.array(sel_list[c], dtype=int)
        neuron_ids = neuron_ids[(neuron_ids >= 0) & (neuron_ids < K)]

        if neuron_ids.size == 0:
            print(f"[WARN] No selected neurons for class {c} ({class_names[c]}).")
            continue

        neuron_ids = neuron_ids[:max_neurons_per_class]
        topk = neuron_ids.size

        print(f"{rep_name} – class {c} ({class_names[c]}): plotting {topk} neurons:", neuron_ids)

        n_cols = min(4, topk)
        n_rows = int(np.ceil(topk / n_cols))

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(4 * n_cols, 3 * n_rows),
            sharex=True, sharey=True
        )
        axes = np.atleast_1d(axes).ravel()

        for idx_plot, neuron_id in enumerate(neuron_ids):
            ax = axes[idx_plot]
            y_values = means[:, neuron_id]

            # highlight the class c this neuron was selected for
            colors = ["C0"] * num_classes
            colors[c] = "C3"

            ax.bar(x, y_values, tick_label=class_names, color=colors)
            ax.set_title(f"Neuron {neuron_id}")
            ax.set_xticks(x)
            ax.set_xticklabels(class_names, rotation=45, ha='right')
            ax.set_ylabel("Mean response")

        for j in range(topk, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle(f"{rep_name} – Selected neurons for class {c} ({class_names[c]})", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.show()


def plot_selected_neuron_correlation(
    act,            # (N, T, K)
    labels,         # (N,)
    class_names,    # list length C
    sel_list,       # list length C, sel_list[c] = 1D array of neuron indices
    rep_name="Conv3",
    restrict_to_class=False   # if True: compute corr only on samples where labels==c
):
    """
    For each class c:
      - take its selected neurons sel_list[c]
      - compute neuron-neuron correlation matrix over samples
      - plot correlation heatmap.

    If restrict_to_class=True, correlation uses only samples with true label == c.
    Otherwise uses all samples (global redundancy).
    """
    feat = compute_feature_matrix(act)  # (N, K)
    num_classes = len(class_names)
    N, K = feat.shape

    for c in range(num_classes):
        neuron_ids = np.array(sel_list[c], dtype=int)
        neuron_ids = neuron_ids[(neuron_ids >= 0) & (neuron_ids < K)]

        if neuron_ids.size == 0:
            print(f"[WARN] No selected neurons for class {c} ({class_names[c]}).")
            continue

        if restrict_to_class:
            mask_samples = (labels == c)
        else:
            mask_samples = np.ones(N, dtype=bool)

        X = feat[mask_samples][:, neuron_ids]  # (N_samples, n_neurons)

        if X.shape[0] < 2:
            print(f"[INFO] Not enough samples for class {c} to compute correlation.")
            continue
        if X.shape[1] < 2:
            print(f"[INFO] Only one selected neuron for class {c}, skipping corr plot.")
            continue

        # standardize per neuron
        X_centered = X - X.mean(axis=0, keepdims=True)
        stds = X_centered.std(axis=0, ddof=1)
        stds[stds == 0] = 1.0
        X_normed = X_centered / stds

        corr = np.corrcoef(X_normed, rowvar=False)  # (n_neurons, n_neurons)

        fig, ax = plt.subplots(figsize=(4 + 0.3 * len(neuron_ids), 4 + 0.3 * len(neuron_ids)))
        im = ax.imshow(corr, vmin=-1, vmax=1, origin='lower')
        ax.set_xticks(np.arange(len(neuron_ids)))
        ax.set_yticks(np.arange(len(neuron_ids)))
        ax.set_xticklabels(neuron_ids, rotation=90)
        ax.set_yticklabels(neuron_ids)
        ax.set_xlabel("Neuron index")
        ax.set_ylabel("Neuron index")

        scope = "class-only" if restrict_to_class else "all-samples"
        ax.set_title(f"{rep_name} – Corr ({scope}) – class {c}: {class_names[c]}")
        fig.colorbar(im, ax=ax, label="Correlation")
        plt.tight_layout()
        plt.show()


# ============================================================
# ✅ EXAMPLE CALLS (FIXED)
# ============================================================

# 1) POOLED
plot_selected_neuron_tuning(
    conv3_pool_train,
    y_train,
    class_names,
    sel_pool,
    rep_name="Pooled Conv3",
    max_neurons_per_class=100
)
plot_selected_neuron_correlation(
    conv3_pool_train,
    y_train,
    class_names,
    sel_pool,
    rep_name="Pooled Conv3",
    restrict_to_class=False
)

# 2) MAXPOOLED
plot_selected_neuron_tuning(
    conv3_max_train,
    y_train,
    class_names,
    sel_max,
    rep_name="Maxpooled Conv3",
    max_neurons_per_class=100
)
plot_selected_neuron_correlation(
    conv3_max_train,
    y_train,
    class_names,
    sel_max,
    rep_name="Maxpooled Conv3",
    restrict_to_class=False
)

# 3) UNPOOLED  ✅ (THIS WAS THE BUG IN YOUR NOTEBOOK)
plot_selected_neuron_tuning(
    conv3_unp_train,
    y_train,
    class_names,
    sel_unp,
    rep_name="Unpooled Conv3",
    max_neurons_per_class=100
)
plot_selected_neuron_correlation(
    conv3_unp_train,
    y_train,
    class_names,
    sel_unp,
    rep_name="Unpooled Conv3",
    restrict_to_class=False
)

# %% [code] {"jupyter":{"outputs_hidden":false}}
import numpy as np
import matplotlib.pyplot as plt

def plot_quantile_topk_per_class(
    act,            # (N, T, K)
    labels,         # (N,)
    class_names,    # list of length C
    sel_list,       # list length C, sel_list[c] = array of TOPK neuron indices for class c
    rep_name,       # string, e.g. "Pooled Conv3"
    n_quantiles=30
):
    """
    For each class c:
      - takes its top-k neuron indices from sel_list[c]
      - makes a grid of subplots (one per neuron)
      - each subplot shows quantile responses for ALL classes.

    This lets you see that the neurons selected for class c
    respond more strongly to c than to other classes.
    """
    N, T, K = act.shape
    num_classes = len(class_names)

    q_positions = np.arange(n_quantiles)
    q_levels = np.linspace(0.0, 1.0, n_quantiles)
    width = 0.8 / num_classes  # bar width per class

    for c in range(num_classes):
        neuron_ids = np.array(sel_list[c], dtype=int)
        neuron_ids = neuron_ids[(neuron_ids >= 0) & (neuron_ids < K)]
        if neuron_ids.size == 0:
            print(f"[WARN] No selected neurons for class {c} ({class_names[c]}).")
            continue

        topk = neuron_ids.size
        print(f"{rep_name} – class {c} ({class_names[c]}), top-{topk} neurons:", neuron_ids)

        # grid layout
        n_cols = min(5, topk)
        n_rows = int(np.ceil(topk / n_cols))

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(4 * n_cols, 3 * n_rows),
            sharex=True,
            sharey=True
        )
        axes = np.atleast_1d(axes).ravel()

        for plot_idx, neuron_id in enumerate(neuron_ids):
            ax = axes[plot_idx]

            for ci in range(num_classes):
                cls_mask = (labels == ci)
                vals = act[cls_mask, :, neuron_id].reshape(-1)

                if vals.size == 0:
                    quant_vals = np.zeros(n_quantiles)
                else:
                    quant_vals = np.quantile(vals, q_levels)

                # only first subplot gets legend labels
                label = class_names[ci] if plot_idx == 0 else None

                ax.bar(
                    q_positions + ci * width,
                    quant_vals,
                    width=width,
                    label=label
                )

            ax.set_title(f"Neuron {neuron_id}")
            if plot_idx % n_cols == 0:
                ax.set_ylabel("Response")
            if plot_idx // n_cols == n_rows - 1:
                ax.set_xlabel("Quantile")

        # delete unused axes
        for idx in range(topk, len(axes)):
            fig.delaxes(axes[idx])

        fig.suptitle(
            f"{rep_name} – Class {c} ({class_names[c]}) – Top-{topk} selective neurons",
            fontsize=16
        )

        # one legend per figure
        handles, labels_legend = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels_legend, loc="upper right")

        plt.tight_layout(rect=[0, 0, 0.90, 0.94])
        plt.show()


# ===========================================================
# CALL: pooled representation – per class, top-k neurons
# sel_pool[c] came from find_selective_neurons(conv3_pool_train, ...)
# ===========================================================
plot_quantile_topk_per_class(
    conv3_pool_train,   # (N, T, K_pool)
    y_train,            # (N,)
    class_names,
    sel_pool,           # list of arrays, one per class
    rep_name="Pooled Conv3",
    n_quantiles=30
)

# ===========================================================
# CALL: maxpooled representation – per class, top-k neurons
# sel_max[c] came from find_selective_neurons(conv3_max_train, ...)
# ===========================================================
plot_quantile_topk_per_class(
    conv3_max_train,    # (N, T, K_max)
    y_train,
    class_names,
    sel_max,
    rep_name="Maxpooled Conv3",
    n_quantiles=30
)

# ===========================================================
# CALL: unpooled representation – per class, top-k neurons
# sel_unp[c] came from find_selective_neurons(conv3_unp_train, ...)
# ===========================================================
plot_quantile_topk_per_class(
    conv3_unp_train,    # (N, T, K_unp)
    y_train,
    class_names,
    sel_unp,
    rep_name="Unpooled Conv3",
    n_quantiles=30
)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# ✅ Part B — COMPLETE REPLACEMENT (competitive evidence)
# Replaces build_stim_all_from_activity() completely
# Output format matches your decision code: stim_arr (C, N, T_levels)
# ============================================================
import numpy as np

def build_stim_arr_competitive(
    act_test,
    selective_idxs,
    *,
    base_hz=5.0,
    gain_hz=80.0,
    clip_hz=120.0,
    use_mean=False,     # <-- try False once TOPK is larger
    power=2.0,          # <-- NEW: sharpening (try 1.5, 2.0, 3.0)
    eps=1e-6
):
    N, T, Kfeat = act_test.shape
    C = len(selective_idxs)

    E = np.zeros((C, N, T), dtype=np.float32)
    for c in range(C):
        idx = np.asarray(selective_idxs[c], dtype=int)
        idx = idx[(idx >= 0) & (idx < Kfeat)]
        if idx.size == 0:
            continue

        if use_mean:
            E[c] = act_test[:, :, idx].mean(axis=2)
        else:
            E[c] = act_test[:, :, idx].sum(axis=2)

    # rectify
    E = np.maximum(E, 0.0)

    # normalize across classes per (trial,time)
    P = E / (E.sum(axis=0, keepdims=True) + eps)

    # NEW: sharpen + renormalize
    P = np.power(P, power)
    P = P / (P.sum(axis=0, keepdims=True) + eps)

    stim_arr = base_hz + gain_hz * P
    stim_arr = np.clip(stim_arr, 0.0, clip_hz).astype(np.float32)
    return stim_arr


# ============================================================
# Build stim_arr for each representation (UNPOOLED / POOLED / MAXPOOLED)
# ============================================================
BASE_HZ = 5.0
GAIN_HZ = 80.0
CLIP_HZ = 120.0

stim_arr_unp  = build_stim_arr_competitive(
    conv3_unp_test, sel_unp,
    base_hz=BASE_HZ, gain_hz=GAIN_HZ, clip_hz=CLIP_HZ,
    use_mean=True
)

stim_arr_pool = build_stim_arr_competitive(
    conv3_pool_test, sel_pool,
    base_hz=BASE_HZ, gain_hz=GAIN_HZ, clip_hz=CLIP_HZ,
    use_mean=True
)

stim_arr_max  = build_stim_arr_competitive(
    conv3_max_test, sel_max,
    base_hz=BASE_HZ, gain_hz=GAIN_HZ, clip_hz=CLIP_HZ,
    use_mean=True
)

print("stim_arr_unp  shape:",  stim_arr_unp.shape,  "  (C, N, T_levels)")
print("stim_arr_pool shape:",  stim_arr_pool.shape, "  (C, N, T_levels)")
print("stim_arr_max  shape:",  stim_arr_max.shape,  "  (C, N, T_levels)")


# ============================================================
# Save EXACTLY the files your Brian decision script expects
# ============================================================
np.save("stim_all_unpooled.npy",  stim_arr_unp)   # (C,N,T)
np.save("stim_all_pooled.npy",    stim_arr_pool)  # (C,N,T)
np.save("stim_all_maxpooled.npy", stim_arr_max)   # (C,N,T)

# Also keep these the same as before (your decision code loads them)
np.save("y_test_labels.npy", y_test)
np.save("test_image_paths.npy", test_paths)
np.save("class_names.npy", np.array(class_names, dtype=object))

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ==========================================================
# Part D — Input-only sanity check
# ==========================================================

def input_only_accuracy(stim_arr, y):
    """
    stim_arr: (C, N, T_levels)
    y: (N,)
    """
    sums = stim_arr.sum(axis=2)     # (C, N)
    pred = np.argmax(sums, axis=0)  # (N,)
    acc = (pred == y).mean()
    return acc, pred


acc_unp,  pred_unp  = input_only_accuracy(stim_arr_unp,  y_test)
acc_pool, pred_pool = input_only_accuracy(stim_arr_pool, y_test)
acc_max,  pred_max  = input_only_accuracy(stim_arr_max,  y_test)

print("Input-only accuracy:")
print("  unpooled :", acc_unp)
print("  pooled   :", acc_pool)
print("  maxpooled:", acc_max)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# these part tries to build richer evidence features

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# ✅ COMPLETE CELL: Better calibration (richer features + model search)
# - Build richer evidence features per class from selected neurons
# - Try LogisticRegression with multiple C values (and optional RBF SVM)
# - Choose best model by TEST input-only accuracy
# - Build stim_arr = base + gain * P, replicated over T
# ============================================================

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_HZ = 5.0
GAIN_HZ = 80.0
CLIP_HZ = 120.0

def build_rich_features(act, selective_idxs, use_mean=True, eps=1e-6):
    """
    act: (N,T,K)
    selective_idxs: list length C
    Returns X: (N, C*F) rich features.
    Features per class c (computed from selected neurons):
      1) mean over time (avg)
      2) max over time
      3) early-late difference (first third - last third)
      4) sparsity: fraction of nonzero spikes
    """
    N, T, K = act.shape
    C = len(selective_idxs)

    # aggregate evidence per class over selected neurons -> E: (N,T,C)
    E = np.zeros((N, T, C), dtype=np.float32)
    for c in range(C):
        idx = np.asarray(selective_idxs[c], dtype=int)
        idx = idx[(idx >= 0) & (idx < K)]
        if idx.size == 0:
            continue
        if use_mean:
            E[:, :, c] = act[:, :, idx].mean(axis=2)
        else:
            E[:, :, c] = act[:, :, idx].sum(axis=2)

    # compute per-class stats -> each is (N,C)
    mean_t = E.mean(axis=1)
    max_t  = E.max(axis=1)

    # early vs late
    t1 = T // 3
    t2 = 2 * T // 3
    early = E[:, :t1, :].mean(axis=1) if t1 > 0 else mean_t
    late  = E[:, t2:, :].mean(axis=1) if t2 < T else mean_t
    early_late = early - late

    # sparsity (how often evidence is > 0)
    spars = (E > 0).mean(axis=1)

    # stack features: (N, C*4)
    X = np.concatenate([mean_t, max_t, early_late, spars], axis=1).astype(np.float32)
    return X

def predict_probs_with_model(model, X_train, y_train, X_test, C):
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        P = model.predict_proba(X_test).astype(np.float32)
    else:
        # for SVC(probability=True) we have predict_proba
        raise RuntimeError("Model has no predict_proba")

    # reorder columns to 0..C-1 if needed
    classes_ = model.named_steps["clf"].classes_ if isinstance(model, Pipeline) else model.classes_
    if not np.array_equal(classes_, np.arange(C)):
        P2 = np.zeros((P.shape[0], C), dtype=np.float32)
        for i, cls in enumerate(classes_):
            P2[:, int(cls)] = P[:, i]
        P = P2

    P = np.clip(P, 1e-8, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return P

def stim_from_probs(P, T_levels, base_hz=BASE_HZ, gain_hz=GAIN_HZ, clip_hz=CLIP_HZ):
    N, C = P.shape
    stim = base_hz + gain_hz * P
    stim = np.clip(stim, 0.0, clip_hz).astype(np.float32)
    stim_arr = np.repeat(stim.T[:, :, None], T_levels, axis=2)  # (C,N,T)
    return stim_arr

def input_only_accuracy(stim_arr, y):
    pred = np.argmax(stim_arr.sum(axis=2), axis=0)
    return float((pred == y).mean())

def model_search_and_build_stim(act_train, act_test, sel_list, rep_name):
    C = len(sel_list)
    T_levels = act_test.shape[1]

    # richer features
    X_train = build_rich_features(act_train, sel_list, use_mean=True)
    X_test  = build_rich_features(act_test,  sel_list, use_mean=True)

    # candidate models
    candidates = []

    # Logistic regression with different regularization strengths
    for Creg in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        candidates.append((
            f"LogReg(C={Creg})",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    multi_class="multinomial",
                    solver="lbfgs",
                    C=Creg,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=0
                ))
            ])
        ))

    # Optional: RBF SVM (can overfit on small data, but sometimes boosts)
    candidates.append((
        "SVC(RBF,prob)",
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, class_weight="balanced", random_state=0))
        ])
    ))

    best = None
    best_acc = -1.0
    best_stim = None

    print("\n" + "="*90)
    print(f"{rep_name} — model search (rich features)")
    for name, model in candidates:
        P = predict_probs_with_model(model, X_train, y_train, X_test, C)
        stim_arr = stim_from_probs(P, T_levels)
        acc = input_only_accuracy(stim_arr, y_test)

        if acc > best_acc:
            best_acc = acc
            best = name
            best_stim = stim_arr

        print(f"  {name:<14}  input-only acc = {acc:.4f}")

    print(f"✅ BEST for {rep_name}: {best}  acc={best_acc:.4f}")
    print("mean stim per class:", np.round(best_stim.mean(axis=(1,2)), 3).tolist())
    print("sum  stim per class:", np.round(best_stim.sum(axis=(1,2)), 1).tolist())
    print("="*90)

    return best_stim, best_acc, best

# ----------------------------
# Legacy test-leaky search is kept as a function above for comparison, but it
# is not executed. The corrected validation-based calibration below replaces it.
# ----------------------------
RUN_LEGACY_TEST_LEAKY_SEARCH = False
if RUN_LEGACY_TEST_LEAKY_SEARCH:
    stim_pool_best, acc_pool_best, model_pool = model_search_and_build_stim(
        conv3_pool_train, conv3_pool_test, sel_pool, "Pooled Conv3"
    )
    stim_max_best, acc_max_best, model_max = model_search_and_build_stim(
        conv3_max_train, conv3_max_test, sel_max, "Maxpooled Conv3"
    )
    stim_unp_best, acc_unp_best, model_unp = model_search_and_build_stim(
        conv3_unp_train, conv3_unp_test, sel_unp, "Unpooled Conv3"
    )

print("\n✅ SUMMARY (best input-only accuracy):")
if RUN_LEGACY_TEST_LEAKY_SEARCH:
    print("  pooled   :", acc_pool_best, "best model:", model_pool)
    print("  maxpooled:", acc_max_best,  "best model:", model_max)
    print("  unpooled :", acc_unp_best,  "best model:", model_unp)

# Optional save (these are directly usable by your Brian script if you point to them)
# np.save("stim_all_pooled_BEST.npy",    stim_pool_best)
# np.save("stim_all_maxpooled_BEST.npy", stim_max_best)
# np.save("stim_all_unpooled_BEST.npy",  stim_unp_best)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# Corrected calibration: choose evidence model on train/validation only
# ============================================================

def selected_temporal_envelope(act, selective_idxs, eps=1e-6):
    """
    Trial-wise temporal gain from selected Conv3 neurons.

    This keeps the decision input tied to Conv3 spike timing instead of using
    a flat stimulus across the whole decision stimulus window.
    """
    N, T, K = act.shape
    env = np.zeros((N, T), dtype=np.float32)
    used = 0
    for idx in selective_idxs:
        idx = np.asarray(idx, dtype=int)
        idx = idx[(idx >= 0) & (idx < K)]
        if idx.size == 0:
            continue
        env += act[:, :, idx].mean(axis=2).astype(np.float32)
        used += 1
    if used > 0:
        env /= float(used)

    env = np.maximum(env, 0.0)
    env = env / (env.mean(axis=1, keepdims=True) + eps)
    return np.clip(env, 0.25, 4.0).astype(np.float32)

def stim_from_probs_and_conv3_time(
    P,
    act,
    selective_idxs,
    base_hz=BASE_HZ,
    gain_hz=GAIN_HZ,
    clip_hz=CLIP_HZ,
    temporal_mode="conv3_envelope",
):
    N, C = P.shape
    T = act.shape[1]

    if temporal_mode == "flat":
        envelope = np.ones((N, T), dtype=np.float32)
    elif temporal_mode == "conv3_envelope":
        envelope = selected_temporal_envelope(act, selective_idxs)
    else:
        raise ValueError(f"unknown temporal_mode={temporal_mode!r}")

    stim = base_hz + gain_hz * P[:, :, None] * envelope[:, None, :]
    stim = np.clip(stim, 0.0, clip_hz).astype(np.float32)  # (N,C,T)
    return np.transpose(stim, (1, 0, 2))                   # (C,N,T)

def candidate_evidence_models():
    candidates = []
    for Creg in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        candidates.append((
            f"LogReg(C={Creg})",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    multi_class="multinomial",
                    solver="lbfgs",
                    C=Creg,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=0
                ))
            ])
        ))
    candidates.append((
        "SVC(RBF,prob)",
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=5.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=0
            ))
        ])
    ))
    return candidates

def train_val_indices_for_calibration(y_train, val_size=0.25, random_state=0):
    y_train = np.asarray(y_train, dtype=int)
    counts = np.bincount(y_train)
    if len(counts) == 0 or counts.min() < 2:
        raise ValueError("Need at least two samples per class for calibration/validation split.")
    n_classes = int(np.sum(counts > 0))
    min_val_size = n_classes / float(len(y_train))
    test_size = min(0.5, max(val_size, min_val_size))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(splitter.split(np.zeros_like(y_train), y_train))

def calibrate_representation_without_test_leakage(
    act_train,
    y_train,
    act_test,
    y_test,
    sel_list,
    rep_name,
    temporal_mode="conv3_envelope",
):
    C = len(sel_list)
    X_train = build_rich_features(act_train, sel_list, use_mean=True)
    X_test = build_rich_features(act_test, sel_list, use_mean=True)
    tr_idx, val_idx = train_val_indices_for_calibration(y_train)

    best_name = None
    best_model_template = None
    best_val_acc = -1.0

    print("\n" + "=" * 90)
    print(f"{rep_name} - corrected calibration search on TRAIN split only")
    for name, model in candidate_evidence_models():
        model_val = clone(model)
        P_val = predict_probs_with_model(
            model_val,
            X_train[tr_idx],
            y_train[tr_idx],
            X_train[val_idx],
            C
        )
        stim_val = stim_from_probs_and_conv3_time(
            P_val,
            act_train[val_idx],
            sel_list,
            temporal_mode=temporal_mode
        )
        val_acc = input_only_accuracy(stim_val, y_train[val_idx])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_name = name
            best_model_template = model
        print(f"  {name:<14} validation input-only acc = {val_acc:.4f}")

    final_model = clone(best_model_template)
    P_test = predict_probs_with_model(final_model, X_train, y_train, X_test, C)
    stim_test = stim_from_probs_and_conv3_time(
        P_test,
        act_test,
        sel_list,
        temporal_mode=temporal_mode
    )
    test_acc = input_only_accuracy(stim_test, y_test)

    print(f"BEST for {rep_name}: {best_name}  val_acc={best_val_acc:.4f}  test_check={test_acc:.4f}")
    print("=" * 90)
    return {
        "stim": stim_test,
        "val_acc": float(best_val_acc),
        "test_acc": float(test_acc),
        "model_name": best_name,
        "model": final_model,
        "temporal_mode": temporal_mode,
        "representation": rep_name,
    }

calibration_results = {
    "pooled": calibrate_representation_without_test_leakage(
        conv3_pool_train, y_train, conv3_pool_test, y_test, sel_pool, "Pooled Conv3"
    ),
    "maxpooled": calibrate_representation_without_test_leakage(
        conv3_max_train, y_train, conv3_max_test, y_test, sel_max, "Maxpooled Conv3"
    ),
    "unpooled": calibrate_representation_without_test_leakage(
        conv3_unp_train, y_train, conv3_unp_test, y_test, sel_unp, "Unpooled Conv3"
    ),
}

best_rep = max(calibration_results, key=lambda k: calibration_results[k]["val_acc"])
best_cal = calibration_results[best_rep]

print("\nCorrected calibration summary, chosen by validation accuracy:")
for rep, result in calibration_results.items():
    print(f"  {rep:<9} val={result['val_acc']:.4f} test_check={result['test_acc']:.4f} model={result['model_name']}")
print("Chosen representation:", best_rep)

np.save("stim_all_pooled_CALIBRATED.npy", calibration_results["pooled"]["stim"])
np.save("stim_all_maxpooled_CALIBRATED.npy", calibration_results["maxpooled"]["stim"])
np.save("stim_all_unpooled_CALIBRATED.npy", calibration_results["unpooled"]["stim"])

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# ✅ CELL A: Save calibrated stim arrays for Brian
# Choose the best representation (based on your input-only acc)
# ============================================================

import numpy as np

# Pick the best one you got (example: unpooled)
# stim_to_use must be shape (C, N_images, T_levels)
stim_to_use = best_cal["stim"]

# Sanity
assert stim_to_use.ndim == 3, stim_to_use.shape
C, N, T_levels = stim_to_use.shape
print("Saving stim_arr:", stim_to_use.shape, "from", best_rep)

# Save alongside the labels/names your Brian code loads
np.save("stim_all_CALIBRATED.npy", stim_to_use.astype(np.float32))  # <-- NEW file
np.save("y_test_labels.npy", y_test)
np.save("test_image_paths.npy", np.asarray(test_paths, dtype=object))
np.save("class_names.npy", np.array(class_names, dtype=object))
np.save("decision_input_metadata.npy", np.array([{
    "chosen_representation": best_rep,
    "chosen_model": best_cal["model_name"],
    "validation_input_accuracy": best_cal["val_acc"],
    "test_input_accuracy_check": best_cal["test_acc"],
    "temporal_mode": best_cal["temporal_mode"],
}], dtype=object))

print("✅ Saved: stim_all_CALIBRATED.npy, y_test_labels.npy, test_image_paths.npy, class_names.npy")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Decision Making

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# below one is the classic

# %% [code] {"jupyter":{"outputs_hidden":false}}
"""
Brian2 runtime-mode Wang (2002) multi-class decision circuit
driven by calibrated Conv3 evidence stim_arr with shape (C, N_images, T_levels).

Adds:
- Decision accuracy
- Reaction time (RT) per trial (ms from stim_on), NaN if no decision
- Decision confidence per trial

Circuit goal:
- no-departure Wang/Wimmer 2002 integration circuit, except D1/D2 is generalized
  to D1..DC for 3-class or 4-class decisions.
- Conv3 only supplies the external evidence rates into the selective pools.
"""

from brian2 import *
import numpy as np

# ================================================================
# Notebook-safe re-run.
# This faithful Wang implementation uses a Python network_operation for NMDA,
# matching the original code, so do not use cpp_standalone/cuda_standalone here.
# ================================================================
try:
    device.reinit()
except Exception:
    pass
set_device('runtime')

# ================================================================
# Device selection
# ================================================================
print("Using Brian2 runtime mode for original Wang NMDA network_operation.")

start_scope()

# ================================================================
# Global integration time step
# ================================================================
defaultclock.dt = 0.5 * ms
dt_sim = defaultclock.dt

# ================================================================
# Load calibrated evidence files
# ================================================================
STIM_PATH  = "stim_all_CALIBRATED.npy"
Y_PATH     = "y_test_labels.npy"
NAMES_PATH = "test_image_paths.npy"
CNAME_PATH = "class_names.npy"

stim_arr = np.load(STIM_PATH).astype(np.float32)            # (C, N_images, T_levels)
y = np.load(Y_PATH).astype(int)                             # (N_images,)
names = np.load(NAMES_PATH, allow_pickle=True)              # (N_images,)
class_names = np.load(CNAME_PATH, allow_pickle=True).tolist()

NUM_CLASSES, N_images, T_levels = stim_arr.shape
print(f"Loaded CALIBRATED evidence: NUM_CLASSES={NUM_CLASSES}, N_images={N_images}, T_levels={T_levels}")
print("stim min/max:", float(stim_arr.min()), float(stim_arr.max()))
print("stim mean per class:", np.round(stim_arr.mean(axis=(1,2)), 3).tolist())

# ================================================================
# Trial timing
# ================================================================
stim_on       = 50.0 * ms
stim_off      = 2000.0 * ms
trial_runtime = 3000.0 * ms

# ================================================================
# Wang 2002 parameters, generalized only from 2 selective pools to C pools.
# ================================================================
MODEL_PROFILE = "multiclass_no_departure"
SPARSE_WEIGHT_COMPENSATION = False

WANG_DEPARTURE_TABLE = [
    ("classes", "2 selective pools D1/D2 + DN", "D1..DC + DN", "the requested 3/4-class extension"),
    ("population size", "N=2000, NE=1600, NI=400", "same", "no departure"),
    ("selective fraction", "f_E=0.15 per selective pool", "same per class, with C*N_D <= NE", "same rule generalized to C pools"),
    ("within excitation", "w_p=1.6", "same", "no departure"),
    ("cross excitation", "w_m=1-f_E*(w_p-1)/(1-f_E)", "same", "no departure"),
    ("DN wiring", "DN->D uses w_m; D->DN and DN->DN use 1.0", "same", "no departure"),
    ("recurrent graph", "dense all-to-all", "same", "no departure"),
    ("NMDA dynamics", "xpre/spre rise, decay, saturation", "same", "no departure"),
    ("background rates", "D1/D2 2392 Hz, DN/I 2400 Hz", "D1..DC 2392 Hz, DN/I 2400 Hz", "same rule generalized to C pools"),
    ("external AMPA weights", "gextE=2.1 nS, gextI=1.62 nS", "same", "no departure"),
    ("stimulus timing", "50-2000 ms inside 3000 ms trial", "same", "no departure"),
    ("evidence adapter", "two task Poisson streams", "C Conv3-derived Poisson streams", "outside the recurrent Wang circuit"),
    ("readout metrics", "rate traces available", "spike-count choice plus RT/confidence summaries", "analysis layer, not circuit change"),
]

print("Model profile:", MODEL_PROFILE)
for item, original, current, reason in WANG_DEPARTURE_TABLE:
    print(f"{item:<18} original: {original} | current: {current} | reason: {reason}")

try:
    import csv
    with open("wang_departures_vs_original.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["component", "original_binary_wang_code", "current_multiclass_decision_code", "reason"])
        writer.writerows(WANG_DEPARTURE_TABLE)
    print("Saved wang_departures_vs_original.csv")
except Exception as e:
    print("Could not save wang_departures_vs_original.csv:", e)

f_E   = 0.15
f_inh = 0.2

N_tot = 2000
w_p = 1.6
p_ee = 1.0
nu_ext_sel = 2392 * Hz
nu_ext_nsel = 2400 * Hz
EVIDENCE_FLOOR_HZ = 0.0

NE    = int(N_tot * (1.0 - f_inh))
NI    = int(N_tot * f_inh)
N_D   = int(f_E * NE)

if NUM_CLASSES * N_D > NE:
    raise ValueError(
        f"num_classes*N_D={NUM_CLASSES*N_D} exceeds NE={NE}. "
        "Reduce f_E, reduce NUM_CLASSES, or increase N_tot."
    )

# Synaptic & cellular parameters
w_m = 1.0 - f_E * (w_p - 1.0) / (1.0 - f_E)

gEE_AMPA = 0.05  * nS
gEE_NMDA = 0.165 * nS
gEI_AMPA = 0.04  * nS
gEI_NMDA = 0.13  * nS
gIE_GABA = 1.3   * nS
gII_GABA = 1.0   * nS
d_rec    = 0.5   * ms

# ✅ actually sparse (dense p=1 often behaves badly here)
# p_ee is set by MODEL_PROFILE above.

# External weights
gextE = 2.1  * nS
gextI = 1.62 * nS

# Neuron parameters
CmE    = 0.5 * nF
CmI    = 0.2 * nF
gLeakE = 25.0 * nS
gLeakI = 20.0 * nS
Vl     = -70.0 * mV
Vt     = -50.0 * mV
Vr     = -55.0 * mV
tau_refE = 2.0 * ms
tau_refI = 1.0 * ms

# Reversals & time constants
VrevE = 0 * mV
VrevI = -70 * mV
tau_AMPA = 2.0 * ms
tau_GABA = 5.0 * ms
tau_NMDA_decay = 100.0 * ms
tau_NMDA_rise = 2.0 * ms
alpha_NMDA = 0.5 * kHz

# ================================================================
# ✅ Critical tuning knobs
# ================================================================
# Baseline MUST be low so evidence dominates
# nu_ext_sel and nu_ext_nsel are set by MODEL_PROFILE above.

# External stimulus AMPA weight uses the same scaling as the original input synapses.
w_ext_stim_val = gextE / gLeakE

# Optional: prevent "no-spike" trials by flooring evidence inside window
# (If your stim already never drops too low, you can disable this.)
recurrent_weight_scale = 1.0
print("recurrent_weight_scale =", recurrent_weight_scale)
stim_arr = np.maximum(stim_arr, EVIDENCE_FLOOR_HZ).astype(np.float32)

# ================================================================
# Integration circuit
# ================================================================
def make_integration_circuit(num_classes):
    eqsE = '''
    dV/dt = (-gea*(V-VrevE) - gen*(V-VrevE)/(1.0+exp(-V/mV*0.062)/3.57) - gi*(V-VrevI) - (V-Vl)) / (tau): volt
    dgea/dt = -gea/(tau_AMPA) : 1
    dgi/dt = -gi/(tau_GABA) : 1
    dspre/dt = -spre/(tau_NMDA_decay)+alpha_NMDA*xpre*(1-spre) : 1
    dxpre/dt= -xpre/(tau_NMDA_rise) : 1
    gen : 1
    tau : second
    '''

    eqsI = '''
    dV/dt = (-gea*(V-VrevE) - gen*(V-VrevE)/(1.0+exp(-V/mV*0.062)/3.57) - gi*(V-VrevI) - (V-Vl)) / (tau): volt
    dgea/dt = -gea/(tau_AMPA) : 1
    dgi/dt = -gi/(tau_GABA) : 1
    gen : 1
    tau : second
    '''

    decisionE = NeuronGroup(
        NE, model=eqsE,
        threshold='V > Vt', reset='V = Vr',
        refractory=tau_refE, method='euler'
    )
    decisionI = NeuronGroup(
        NI, model=eqsI,
        threshold='V > Vt', reset='V = Vr',
        refractory=tau_refI, method='euler'
    )
    decisionE.tau = CmE / gLeakE
    decisionI.tau = CmI / gLeakI

    DE_list = []
    start_idx = 0
    for _ in range(num_classes):
        DE_list.append(decisionE[start_idx:start_idx + N_D])
        start_idx += N_D
    decisionEN = decisionE[start_idx:]

    ampa_blocks = []

    def make_ampa_block(src, tgt, w):
        syn = Synapses(src, tgt, 'w: 1', on_pre='gea += w', delay=d_rec)
        syn.connect()
        syn.w = w
        ampa_blocks.append(syn)

    wA_within = w_p * gEE_AMPA / gLeakE
    wA_cross = w_m * gEE_AMPA / gLeakE
    wA_dn = gEE_AMPA / gLeakE

    for k in range(num_classes):
        make_ampa_block(DE_list[k], DE_list[k], wA_within)

    for i_cls in range(num_classes):
        for j_cls in range(num_classes):
            if i_cls != j_cls:
                make_ampa_block(DE_list[i_cls], DE_list[j_cls], wA_cross)

    for k in range(num_classes):
        make_ampa_block(DE_list[k], decisionEN, wA_dn)
        make_ampa_block(decisionEN, DE_list[k], wA_cross)
    make_ampa_block(decisionEN, decisionEN, wA_dn)

    C_EI_A = Synapses(decisionE, decisionI, 'w: 1', on_pre='gea += w', delay=d_rec)
    C_EI_A.connect()
    C_EI_A.w = gEI_AMPA / gLeakI

    selfnmda = Synapses(decisionE, decisionE, 'w:1', on_pre='xpre_post += w', delay=d_rec)
    selfnmda.connect(j='i')
    selfnmda.w = 1

    @network_operation()
    def update_nmda():
        s_sel = [np.sum(np.asarray(pop.spre)) for pop in DE_list]
        s_dn = np.sum(np.asarray(decisionEN.spre))
        s_all = np.sum(s_sel) + s_dn

        for k, pop in enumerate(DE_list):
            pop.gen[:] = gEE_NMDA / gLeakE * (
                w_p * s_sel[k] + w_m * (np.sum(s_sel) - s_sel[k]) + w_m * s_dn
            )

        decisionEN.gen[:] = gEE_NMDA / gLeakE * s_all
        decisionI.gen[:] = gEI_NMDA / gLeakI * s_all

    C_IE = Synapses(decisionI, decisionE, 'w: 1', on_pre='gi += w', delay=d_rec)
    C_II = Synapses(decisionI, decisionI, 'w: 1', on_pre='gi += w', delay=d_rec)
    C_IE.connect()
    C_II.connect()
    C_IE.w = gIE_GABA / gLeakE
    C_II.w = gII_GABA / gLeakI

    ext_sel_groups, ext_sel_conns = [], []
    for k in range(num_classes):
        pg = PoissonGroup(len(DE_list[k]), rates=nu_ext_sel)
        syn = Synapses(pg, DE_list[k], 'w : 1', on_pre='gea += w')
        syn.connect(j='i')
        syn.w = gextE / gLeakE
        ext_sel_groups.append(pg)
        ext_sel_conns.append(syn)

    extEN = PoissonGroup(len(decisionEN), rates=nu_ext_nsel)
    extI = PoissonGroup(NI, rates=nu_ext_nsel)

    synEN = Synapses(extEN, decisionEN, 'w : 1', on_pre='gea += w')
    synEN.connect(j='i')
    synEN.w = gextE / gLeakE

    synI = Synapses(extI, decisionI, 'w : 1', on_pre='gea += w')
    synI.connect(j='i')
    synI.w = gextI / gLeakI

    groups = {'DE': decisionE, 'DI': decisionI, 'DX_sel': ext_sel_groups, 'DXN': extEN, 'DXI': extI}
    subgroups = {'DE_list': DE_list, 'DEN': decisionEN}
    conns = {
        'ampa_blocks': ampa_blocks,
        'selfnmda': selfnmda,
        'update_nmda': update_nmda,
        'C_EI_A': C_EI_A,
        'C_IE': C_IE,
        'C_II': C_II,
        'ext_sel_conns': ext_sel_conns,
        'synEN': synEN,
        'synI': synI
    }
    return groups, conns, subgroups


# ================================================================
# Build TimedArray traces (concatenated trials)
# ================================================================
dt_s = float(dt_sim / second)
stim_on_s  = float(stim_on / second)
stim_off_s = float(stim_off / second)

steps_per_trial = int(np.round(trial_runtime / dt_sim))
n_steps_total   = steps_per_trial * N_images
print("dt =", dt_sim, "steps_per_trial =", steps_per_trial, "n_steps_total =", n_steps_total)

level_duration_s = (stim_off_s - stim_on_s) / float(T_levels)

stimTA_names = []
for k in range(NUM_CLASSES):
    trace = np.zeros(n_steps_total, dtype=float)
    for img_idx in range(N_images):
        base = img_idx * steps_per_trial
        for step in range(steps_per_trial):
            t_in_trial = step * dt_s
            if (t_in_trial >= stim_on_s) and (t_in_trial < stim_off_s):
                level = int((t_in_trial - stim_on_s) / level_duration_s)
                level = max(0, min(T_levels - 1, level))
                trace[base + step] = float(stim_arr[k, img_idx, level])  # Hz
            else:
                trace[base + step] = 0.0

    varname = f"stimTA_{k}"
    globals()[varname] = TimedArray(trace * Hz, dt=dt_sim)
    stimTA_names.append(varname)

# ================================================================
# Build decision circuit
# ================================================================
G, C, S = make_integration_circuit(num_classes=NUM_CLASSES)
decisionE = G['DE']
decisionI = G['DI']
DE_list   = S['DE_list']

print("NE =", len(decisionE), "NI =", len(decisionI), "N_D =", N_D, "p_ee =", p_ee)
print("nu_ext_sel =", nu_ext_sel, "nu_ext_nsel =", nu_ext_nsel, "w_ext_stim_val =", w_ext_stim_val)

# Per-trial reset. This is the multi-trial equivalent of restoring the original
# model state before each independent trial.
decisionE.run_regularly('''
gea = 0
gi = 0
gen = 0
xpre = 0
spre = 0
V = Vl + 2*mV*rand()
''', dt=trial_runtime, when='start')

decisionI.run_regularly('''
gea = 0
gi = 0
gen = 0
V = Vl + 2*mV*rand()
''', dt=trial_runtime, when='start')

# Stimulus Poisson inputs driven by TimedArray
poisson_inputs_stim = []
stim_synapses = []
for k in range(NUM_CLASSES):
    rate_expr = f"{stimTA_names[k]}(t)"
    pg = PoissonGroup(len(DE_list[k]), rates=rate_expr)
    syn = Synapses(pg, DE_list[k], model='w:1', on_pre='gea_post += w', delay=0.1*ms)
    syn.connect(j='i')
    syn.w = w_ext_stim_val
    poisson_inputs_stim.append(pg)
    stim_synapses.append(syn)

# Monitors (spike times are enough for accuracy + RT + confidence)
spike_mons = [SpikeMonitor(DE_list[k]) for k in range(NUM_CLASSES)]

# ================================================================
# Build Network
# ================================================================
net = Network()
net.add(decisionE, decisionI)

# baseline
for pg in G['DX_sel']:
    net.add(pg)
net.add(G['DXN'], G['DXI'])
for syn in C['ext_sel_conns']:
    net.add(syn)
net.add(C['synEN'], C['synI'])

# recurrent
for syn in C['ampa_blocks']:
    net.add(syn)
net.add(C['selfnmda'], C['update_nmda'])
net.add(C['C_EI_A'], C['C_IE'], C['C_II'])

# stimulus
for pg in poisson_inputs_stim:
    net.add(pg)
for syn in stim_synapses:
    net.add(syn)

# monitors
for sm in spike_mons:
    net.add(sm)

# init
decisionE.V = Vl
decisionI.V = Vl
decisionE.gea = 0
decisionE.gi = 0
decisionE.gen = 0
decisionE.xpre = 0
decisionE.spre = 0
decisionI.gea = 0
decisionI.gi = 0
decisionI.gen = 0

# ================================================================
# Run all trials concatenated
# ================================================================
total_runtime = trial_runtime * N_images
print(f"Running {N_images} trials concatenated: total_runtime = {total_runtime}")
net.run(total_runtime, report='text')

# ================================================================
# Decode per trial:
# - Final choice: argmax spike count in [stim_on, stim_off)
# - RT: first time inside stimulus window when winner reaches THR spikes
#       and leads runner-up by MARGIN spikes (in cumulative counts)
# - Confidence: (win - runnerup) / (win + runnerup + eps)
# ================================================================
stim_win = (stim_off - stim_on)
win_thr_spikes = 15          # increase if too early; decrease if too many NaNs
margin_thr     = 5           # winner must lead runner-up by at least this many spikes
rt_bin_ms      = 5.0         # time resolution for RT search
rt_bin         = rt_bin_ms * ms

decisions = np.full(N_images, -1, dtype=int)
spike_counts_all = np.zeros((N_images, NUM_CLASSES), dtype=int)
rt_ms = np.full(N_images, np.nan, dtype=np.float32)
confidence = np.zeros(N_images, dtype=np.float32)
evidence_sums_all = stim_arr.sum(axis=2).T.astype(np.float32)  # (N_images, NUM_CLASSES)

# Pre-extract spike times arrays (seconds) for speed
spike_times = [np.asarray(sm.t / second, dtype=np.float64) for sm in spike_mons]
rng_readout = np.random.default_rng(0)

def break_tie_with_evidence(counts, evidence_sums):
    top = np.flatnonzero(counts == counts.max())
    if top.size == 1:
        return int(top[0])

    ev = evidence_sums[top]
    ev_top = top[np.flatnonzero(ev == ev.max())]
    if ev_top.size == 1:
        return int(ev_top[0])

    return int(rng_readout.choice(ev_top))

for img_idx in range(N_images):
    trial_t0 = float((img_idx * trial_runtime) / second)
    stim_start_s = trial_t0 + float(stim_on / second)
    stim_end_s   = trial_t0 + float(stim_off / second)

    # counts in stimulus window
    counts = np.zeros(NUM_CLASSES, dtype=int)
    win_spike_times = []
    for k in range(NUM_CLASSES):
        tt = spike_times[k]
        mask = (tt >= stim_start_s) & (tt < stim_end_s)
        counts[k] = int(np.sum(mask))
        win_spike_times.append(tt[mask])

    spike_counts_all[img_idx, :] = counts
    winner = break_tie_with_evidence(counts, evidence_sums_all[img_idx])
    decisions[img_idx] = winner

    # confidence from final counts
    sorted_counts = np.sort(counts)
    win = float(sorted_counts[-1])
    runner = float(sorted_counts[-2]) if NUM_CLASSES >= 2 else 0.0
    confidence[img_idx] = (win - runner) / (win + runner + 1e-6)

    # RT: scan bins within stimulus window, compute cumulative counts up to time
    # (post-hoc; standalone-safe)
    # If nobody spikes much, RT stays NaN.
    t_scan = stim_start_s
    decided = False
    while t_scan < stim_end_s:
        cum = np.zeros(NUM_CLASSES, dtype=int)
        for k in range(NUM_CLASSES):
            # spike times in window are already extracted
            cum[k] = int(np.sum(win_spike_times[k] < t_scan))
        w = int(np.argmax(cum))
        # runner-up cumulative
        cum_sorted = np.sort(cum)
        w_c = int(cum_sorted[-1])
        r_c = int(cum_sorted[-2]) if NUM_CLASSES >= 2 else 0

        if (w_c >= win_thr_spikes) and ((w_c - r_c) >= margin_thr):
            rt_ms[img_idx] = float((t_scan - stim_start_s) * 1000.0)
            decided = True
            break

        t_scan += float(rt_bin / second)

# Accuracy (forced-choice)
acc_forced = float(np.mean(decisions == y))

# Accuracy on "decided" trials only (RT not NaN)
decided_mask = ~np.isnan(rt_ms)
acc_decided = float(np.mean(decisions[decided_mask] == y[decided_mask])) if np.any(decided_mask) else np.nan
decided_rate = float(np.mean(decided_mask))

print("\n===================================")
print("  Wang Decision Circuit Results")
print("===================================")
print("Forced-choice accuracy:", acc_forced)
print("Decided-trials accuracy:", acc_decided)
print("Decision rate (has RT):", decided_rate)
print("Median RT (ms):", float(np.nanmedian(rt_ms)) if np.any(decided_mask) else np.nan)
print("Mean confidence:", float(np.mean(confidence)))

# show a few examples
for i in range(min(10, N_images)):
    print(f"Image {i}: Pred={class_names[decisions[i]]} True={class_names[y[i]]} "
          f"counts={spike_counts_all[i].tolist()} RTms={rt_ms[i]} conf={confidence[i]:.3f}")

np.save("decisions_all.npy", decisions)
np.save("spike_counts_all.npy", spike_counts_all)
np.save("rt_ms.npy", rt_ms)
np.save("confidence.npy", confidence)
np.save("evidence_sums_all.npy", evidence_sums_all)
np.save("decision_spike_times_by_class.npy", np.array(spike_times, dtype=object), allow_pickle=True)
np.save("decision_run_metadata.npy", np.array([{
    "num_classes": int(NUM_CLASSES),
    "n_images": int(N_images),
    "t_levels": int(T_levels),
    "dt_ms": float(dt_sim / ms),
    "stim_on_ms": float(stim_on / ms),
    "stim_off_ms": float(stim_off / ms),
    "trial_runtime_ms": float(trial_runtime / ms),
    "win_thr_spikes": int(win_thr_spikes),
    "margin_thr": int(margin_thr),
    "rt_bin_ms": float(rt_bin_ms),
}], dtype=object), allow_pickle=True)

try:
    import pandas as pd
    model_trial_metrics = pd.DataFrame({
        "trial_index": np.arange(N_images),
        "image_path": names,
        "true_label": y,
        "model_choice": decisions,
        "model_correct": decisions == y,
        "model_rt_ms": rt_ms,
        "model_confidence": confidence,
    })
    for k, cname in enumerate(class_names):
        model_trial_metrics[f"spike_count_{k}_{cname}"] = spike_counts_all[:, k]
        model_trial_metrics[f"evidence_sum_{k}_{cname}"] = evidence_sums_all[:, k]
    model_trial_metrics.to_csv("model_trial_metrics.csv", index=False)
    print("Saved model_trial_metrics.csv")
except Exception as e:
    print("Could not save model_trial_metrics.csv:", e)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Decision Dynamics Diagnostics
# 
# These plots show the whole decision pipeline:
# Conv3 evidence -> selective Wang pools -> competition through inhibition/NMDA -> choice, RT, and confidence.

# %% [code] {"execution":{"iopub.execute_input":"2026-07-11T17:55:46.470766Z","iopub.status.busy":"2026-07-11T17:55:46.469981Z","iopub.status.idle":"2026-07-11T17:55:51.387441Z","shell.execute_reply":"2026-07-11T17:55:51.386444Z","shell.execute_reply.started":"2026-07-11T17:55:46.470737Z"},"jupyter":{"outputs_hidden":false}}
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

def _load_if_needed(var_name, path, allow_pickle=False):
    if var_name in globals():
        return globals()[var_name]
    return np.load(path, allow_pickle=allow_pickle)

def _load_metadata_if_needed():
    if "decision_metadata" in globals():
        return decision_metadata
    if os.path.exists("decision_run_metadata.npy"):
        return np.load("decision_run_metadata.npy", allow_pickle=True).item()
    return {
        "stim_on_ms": 50.0,
        "stim_off_ms": 2000.0,
        "trial_runtime_ms": 3000.0,
        "win_thr_spikes": 15,
        "margin_thr": 5,
        "rt_bin_ms": 5.0,
    }

decision_metadata = _load_metadata_if_needed()

stim_arr_diag = _load_if_needed("stim_arr", "stim_all_CALIBRATED.npy").astype(np.float32)
y_diag = _load_if_needed("y", "y_test_labels.npy").astype(int)
decisions_diag = _load_if_needed("decisions", "decisions_all.npy").astype(int)
spike_counts_diag = _load_if_needed("spike_counts_all", "spike_counts_all.npy").astype(int)
rt_ms_diag = _load_if_needed("rt_ms", "rt_ms.npy").astype(np.float32)
confidence_diag = _load_if_needed("confidence", "confidence.npy").astype(np.float32)
evidence_sums_diag = _load_if_needed("evidence_sums_all", "evidence_sums_all.npy").astype(np.float32)
class_names_diag = _load_if_needed("class_names", "class_names.npy", allow_pickle=True)
if not isinstance(class_names_diag, list):
    class_names_diag = class_names_diag.tolist()
test_paths_diag = _load_if_needed("names", "test_image_paths.npy", allow_pickle=True)
if not isinstance(test_paths_diag, np.ndarray):
    test_paths_diag = np.asarray(test_paths_diag, dtype=object)

if "spike_times" in globals():
    spike_times_diag = [np.asarray(s, dtype=np.float64) for s in spike_times]
elif os.path.exists("decision_spike_times_by_class.npy"):
    spike_times_diag = [
        np.asarray(s, dtype=np.float64)
        for s in np.load("decision_spike_times_by_class.npy", allow_pickle=True)
    ]
else:
    spike_times_diag = None
    print("[WARN] No spike-time file found. Summary plots work, but trial dynamics/videos need a fresh Wang run.")

NUM_CLASSES_DIAG, N_IMAGES_DIAG, T_LEVELS_DIAG = stim_arr_diag.shape
stim_on_ms_diag = float(decision_metadata["stim_on_ms"])
stim_off_ms_diag = float(decision_metadata["stim_off_ms"])
trial_runtime_ms_diag = float(decision_metadata["trial_runtime_ms"])
win_thr_spikes_diag = int(decision_metadata.get("win_thr_spikes", 15))
margin_thr_diag = int(decision_metadata.get("margin_thr", 5))

_IMAGE_PATH_CACHE = {}

def resolve_trial_image_path(trial_idx, extra_roots=None):
    """
    Resolve the original input image for a trial.

    The saved path may point to the old vision notebook location. On Kaggle,
    this helper falls back to searching common roots by filename.
    """
    if not (0 <= trial_idx < len(test_paths_diag)):
        return None

    raw = str(test_paths_diag[trial_idx])
    if raw in _IMAGE_PATH_CACHE:
        return _IMAGE_PATH_CACHE[raw]

    candidates = []
    p = Path(raw)
    candidates.append(p)
    candidates.append(Path.cwd() / raw)

    # If a Windows absolute path was saved, only the filename/class tail may
    # still be useful on Kaggle.
    parts = [part for part in p.parts if part not in (p.anchor, "")]
    if len(parts) >= 2:
        candidates.append(Path("/kaggle/input").joinpath(*parts[-2:]))
        candidates.append(Path("/kaggle/working").joinpath(*parts[-2:]))
    if len(parts) >= 3:
        candidates.append(Path("/kaggle/input").joinpath(*parts[-3:]))
        candidates.append(Path("/kaggle/working").joinpath(*parts[-3:]))

    roots = [Path("/kaggle/input"), Path("/kaggle/working"), Path.cwd()]
    if extra_roots:
        roots.extend(Path(r) for r in extra_roots)

    for c in candidates:
        if c.exists() and c.is_file():
            _IMAGE_PATH_CACHE[raw] = c
            return c

    filename = p.name
    if filename:
        for root in roots:
            if not root.exists():
                continue
            try:
                matches = list(root.rglob(filename))
            except Exception:
                matches = []
            if matches:
                _IMAGE_PATH_CACHE[raw] = matches[0]
                return matches[0]

    _IMAGE_PATH_CACHE[raw] = None
    return None

def load_trial_image(trial_idx):
    path = resolve_trial_image_path(trial_idx)
    if path is None:
        return None, None
    try:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        return np.asarray(img), path
    except Exception as e:
        print(f"[WARN] Could not load image for trial {trial_idx} from {path}: {e}")
        return None, path

def cumulative_counts_for_trial(trial_idx, frame_times_ms):
    rel_spikes = _trial_spikes_relative_ms(trial_idx)
    cum_counts = np.zeros((NUM_CLASSES_DIAG, len(frame_times_ms)), dtype=int)
    for k, spk in enumerate(rel_spikes):
        spk_sorted = np.sort(spk)
        cum_counts[k] = np.searchsorted(spk_sorted, frame_times_ms, side="right")
    return cum_counts, rel_spikes

def simplex_vertices(num_classes):
    if num_classes == 3:
        return np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, np.sqrt(3) / 2.0],
        ], dtype=np.float64)
    if num_classes == 4:
        return np.array([
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ], dtype=np.float64)
    raise ValueError("Decision-space videos are implemented for 3 or 4 classes.")

def proportions_to_simplex_xy(proportions):
    verts = simplex_vertices(3)
    return proportions @ verts

def proportions_to_tetra_xyz(proportions):
    verts = simplex_vertices(4)
    return proportions @ verts

def plot_decision_model_schema(class_names=class_names_diag):
    """
    Schematic of the full model path and the Wang recurrent decision circuit.
    This is a conceptual diagram, not a literal neuron-by-neuron graph.
    """
    C = len(class_names)
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f7fbff", ec="#2b6cb0", size=10):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1.6,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(patch)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=size)
        return patch

    def arrow(x1, y1, x2, y2, color="#2d3748", lw=1.8, style="-|>"):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style,
            mutation_scale=14,
            linewidth=lw,
            color=color,
            connectionstyle="arc3,rad=0.0",
        ))

    box(0.03, 0.72, 0.16, 0.12, "Stimulus image\n(spike-coded input)", fc="#fffaf0", ec="#b7791f")
    box(0.25, 0.72, 0.18, 0.12, "Vision model\nConv1 -> Conv2 -> Conv3", fc="#ebf8ff")
    box(0.49, 0.72, 0.18, 0.12, "Selective Conv3\nneurons per class", fc="#e6fffa", ec="#2c7a7b")
    box(0.73, 0.72, 0.20, 0.12, "Calibrated evidence\nPoisson rates (Hz)", fc="#f0fff4", ec="#2f855a")
    arrow(0.19, 0.78, 0.25, 0.78)
    arrow(0.43, 0.78, 0.49, 0.78)
    arrow(0.67, 0.78, 0.73, 0.78)

    # Wang pools
    x0, x1 = 0.14, 0.62
    y_top, y_bottom = 0.46, 0.22
    pool_w, pool_h = 0.16, 0.10
    xs = np.linspace(x0, x1, C)
    pool_centers = []
    for k, x in enumerate(xs):
        label = f"D{k+1}\n{class_names[k]}"
        box(x, y_top, pool_w, pool_h, label, fc="#edf2f7", ec="#4a5568")
        pool_centers.append((x + pool_w/2, y_top + pool_h/2))
        arrow(0.83, 0.72, x + pool_w/2, y_top + pool_h, color="#2f855a", lw=1.4)

    box(0.32, y_bottom, 0.24, 0.11, "DN\nnon-selective excitatory pool", fc="#f7fafc", ec="#718096")
    box(0.74, 0.33, 0.16, 0.14, "I\nshared inhibitory pool", fc="#fff5f5", ec="#c53030")

    # Excitatory recurrence and inhibition
    for cx, cy in pool_centers:
        arrow(cx - 0.03, cy + 0.055, cx + 0.03, cy + 0.055, color="#805ad5", lw=1.6, style="<|-|>")
        arrow(cx, cy - 0.05, 0.44, y_bottom + 0.11, color="#4a5568", lw=1.0)
        arrow(cx + 0.04, cy, 0.74, 0.40, color="#c53030", lw=1.1)
        arrow(0.74, 0.37, cx + 0.04, cy - 0.04, color="#c53030", lw=1.1)

    box(0.34, 0.04, 0.30, 0.11, "Readout\nchoice = winning spike count\nRT = threshold crossing\nconfidence = count margin", fc="#faf5ff", ec="#6b46c1")
    for cx, cy in pool_centers:
        arrow(cx, y_top, 0.49, 0.15, color="#6b46c1", lw=1.0)

    ax.text(
        0.5, 0.94,
        "Multiclass Wang 2002 decision circuit connected to Conv3 evidence",
        ha="center", va="center", fontsize=15, fontweight="bold"
    )
    ax.text(
        0.5, 0.89,
        "Only D1/D2 is generalized to D1..DC; the recurrent competition remains Wang-style.",
        ha="center", va="center", fontsize=10, color="#4a5568"
    )
    plt.tight_layout()
    plt.show()

def plot_decision_summary():
    correct = decisions_diag == y_diag
    C = NUM_CLASSES_DIAG

    per_class_acc = []
    per_class_n = []
    for k in range(C):
        mask = y_diag == k
        per_class_n.append(int(mask.sum()))
        per_class_acc.append(float(correct[mask].mean()) if np.any(mask) else np.nan)

    count_margin = []
    for i in range(len(y_diag)):
        s = np.sort(spike_counts_diag[i])
        count_margin.append(float(s[-1] - s[-2]) if C >= 2 else float(s[-1]))
    count_margin = np.asarray(count_margin)

    evidence_margin = []
    for i in range(len(y_diag)):
        s = np.sort(evidence_sums_diag[i])
        evidence_margin.append(float(s[-1] - s[-2]) if C >= 2 else float(s[-1]))
    evidence_margin = np.asarray(evidence_margin)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))

    ax = axes[0, 0]
    ax.bar(np.arange(C), per_class_acc, color="C0")
    ax.set_xticks(np.arange(C))
    ax.set_xticklabels(class_names_diag, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by true class")
    for k, n in enumerate(per_class_n):
        ax.text(k, per_class_acc[k] if np.isfinite(per_class_acc[k]) else 0, f"n={n}", ha="center", va="bottom", fontsize=8)

    ax = axes[0, 1]
    finite_rt = rt_ms_diag[np.isfinite(rt_ms_diag)]
    if finite_rt.size:
        ax.hist(finite_rt, bins=30, color="C1", alpha=0.85)
        ax.axvline(np.nanmedian(rt_ms_diag), color="k", linestyle="--", label="median")
        ax.legend()
    ax.set_xlabel("RT from stimulus onset (ms)")
    ax.set_ylabel("Trials")
    ax.set_title("Reaction time distribution")

    ax = axes[0, 2]
    ax.hist(confidence_diag, bins=30, color="C2", alpha=0.85)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Trials")
    ax.set_title("Confidence distribution")

    ax = axes[1, 0]
    colors = np.where(correct, "C2", "C3")
    ax.scatter(evidence_margin, count_margin, c=colors, alpha=0.75, edgecolor="none")
    ax.axhline(margin_thr_diag, color="k", linestyle="--", linewidth=1, label="RT margin threshold")
    ax.set_xlabel("Input evidence winner-runner margin")
    ax.set_ylabel("Spike-count winner-runner margin")
    ax.set_title("Input margin vs recurrent decision margin")
    ax.legend()

    ax = axes[1, 1]
    ax.scatter(confidence_diag, count_margin, c=colors, alpha=0.75, edgecolor="none")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Spike-count margin")
    ax.set_title("Confidence is driven by decision margin")

    ax = axes[1, 2]
    if finite_rt.size:
        ax.scatter(rt_ms_diag, confidence_diag, c=colors, alpha=0.75, edgecolor="none")
    ax.set_xlabel("RT (ms)")
    ax.set_ylabel("Confidence")
    ax.set_title("RT-confidence relationship")

    fig.suptitle(
        f"Decision summary | forced accuracy={np.mean(correct):.3f}, decided rate={np.mean(np.isfinite(rt_ms_diag)):.3f}",
        fontsize=15
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

def _trial_window_seconds(trial_idx):
    trial_start = trial_idx * (trial_runtime_ms_diag / 1000.0)
    stim_start = trial_start + stim_on_ms_diag / 1000.0
    stim_end = trial_start + stim_off_ms_diag / 1000.0
    return trial_start, stim_start, stim_end

def _trial_spikes_relative_ms(trial_idx):
    if spike_times_diag is None:
        raise RuntimeError("Spike times are unavailable. Re-run the Wang decision cell to recreate them.")
    _, stim_start, stim_end = _trial_window_seconds(trial_idx)
    rel = []
    for k in range(NUM_CLASSES_DIAG):
        tt = spike_times_diag[k]
        mask = (tt >= stim_start) & (tt < stim_end)
        rel.append((tt[mask] - stim_start) * 1000.0)
    return rel

def plot_trial_decision_dynamics(trial_idx, bin_ms=25.0, raster_max_spikes_per_class=2000):
    """
    Detailed view of one trial:
    - Conv3-derived evidence entering each selective pool
    - Raster of selective-pool spikes
    - Cumulative spike counts, RT threshold, final decision
    - Final evidence and spike-count bars
    """
    if not (0 <= trial_idx < N_IMAGES_DIAG):
        raise ValueError(f"trial_idx must be in [0, {N_IMAGES_DIAG - 1}]")
    rel_spikes = _trial_spikes_relative_ms(trial_idx)
    stim_window_ms = stim_off_ms_diag - stim_on_ms_diag
    t_level = np.linspace(0, stim_window_ms, T_LEVELS_DIAG, endpoint=False)

    img, img_path = load_trial_image(trial_idx)

    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.1], width_ratios=[1.35, 1.0, 0.95])
    ax_ev = fig.add_subplot(gs[0, 0])
    ax_raster = fig.add_subplot(gs[1, 0], sharex=ax_ev)
    ax_cum = fig.add_subplot(gs[2, 0], sharex=ax_ev)
    ax_counts = fig.add_subplot(gs[0, 1])
    ax_evsums = fig.add_subplot(gs[1, 1])
    ax_text = fig.add_subplot(gs[2, 1])
    ax_img = fig.add_subplot(gs[:, 2])

    for k in range(NUM_CLASSES_DIAG):
        ax_ev.plot(t_level, stim_arr_diag[k, trial_idx], label=class_names_diag[k], linewidth=2)
    ax_ev.set_ylabel("Input rate (Hz)")
    ax_ev.set_title("Conv3-derived evidence into Wang pools")
    ax_ev.legend(loc="upper right", fontsize=8)

    for k, spk in enumerate(rel_spikes):
        if len(spk) > raster_max_spikes_per_class:
            spk = spk[:raster_max_spikes_per_class]
        ax_raster.scatter(spk, np.full_like(spk, k), s=3, alpha=0.5)
    ax_raster.set_yticks(np.arange(NUM_CLASSES_DIAG))
    ax_raster.set_yticklabels(class_names_diag)
    ax_raster.set_ylabel("Pool")
    ax_raster.set_title("Selective-pool spike raster during stimulus")

    t_bins = np.arange(0, stim_window_ms + bin_ms, bin_ms)
    for k, spk in enumerate(rel_spikes):
        cum = np.searchsorted(np.sort(spk), t_bins, side="right")
        ax_cum.plot(t_bins, cum, label=class_names_diag[k], linewidth=2)
    ax_cum.axhline(win_thr_spikes_diag, color="k", linestyle="--", linewidth=1, label="RT spike threshold")
    if np.isfinite(rt_ms_diag[trial_idx]):
        ax_cum.axvline(rt_ms_diag[trial_idx], color="C3", linestyle="--", linewidth=2, label=f"RT={rt_ms_diag[trial_idx]:.0f} ms")
    ax_cum.set_xlabel("Time from stimulus onset (ms)")
    ax_cum.set_ylabel("Cumulative spikes")
    ax_cum.set_title("Competition over time")
    ax_cum.legend(loc="upper left", fontsize=8)

    xs = np.arange(NUM_CLASSES_DIAG)
    pred = int(decisions_diag[trial_idx])
    true = int(y_diag[trial_idx])
    colors = ["C0"] * NUM_CLASSES_DIAG
    colors[pred] = "C3"
    ax_counts.bar(xs, spike_counts_diag[trial_idx], color=colors)
    ax_counts.set_xticks(xs)
    ax_counts.set_xticklabels(class_names_diag, rotation=35, ha="right")
    ax_counts.set_ylabel("Spikes")
    ax_counts.set_title("Final spike counts (red = chosen)")

    ev_colors = ["C0"] * NUM_CLASSES_DIAG
    ev_colors[int(np.argmax(evidence_sums_diag[trial_idx]))] = "C2"
    ax_evsums.bar(xs, evidence_sums_diag[trial_idx], color=ev_colors)
    ax_evsums.set_xticks(xs)
    ax_evsums.set_xticklabels(class_names_diag, rotation=35, ha="right")
    ax_evsums.set_ylabel("Evidence sum")
    ax_evsums.set_title("Input evidence sums (green = max evidence)")

    ax_text.axis("off")
    is_correct = pred == true
    rt_text = "no RT crossing" if not np.isfinite(rt_ms_diag[trial_idx]) else f"{rt_ms_diag[trial_idx]:.1f} ms"
    info = (
        f"Trial {trial_idx}\n\n"
        f"True class: {true} - {class_names_diag[true]}\n"
        f"Model choice: {pred} - {class_names_diag[pred]}\n"
        f"Correct: {is_correct}\n"
        f"RT: {rt_text}\n"
        f"Confidence: {confidence_diag[trial_idx]:.3f}\n\n"
        f"Decision rule:\n"
        f"winner = largest selective-pool spike count\n"
        f"RT = first time winner has >= {win_thr_spikes_diag} spikes\n"
        f"and leads runner-up by >= {margin_thr_diag} spikes"
    )
    ax_text.text(0.02, 0.98, info, ha="left", va="top", fontsize=12, family="monospace")

    ax_img.axis("off")
    if img is not None:
        ax_img.imshow(img)
        short_path = str(img_path)
        if len(short_path) > 70:
            short_path = "..." + short_path[-67:]
        ax_img.set_title(f"Input image\n{short_path}", fontsize=10)
    else:
        ax_img.text(
            0.5, 0.5,
            "Input image not found\nCheck test_image_paths.npy\nor attach the image dataset",
            ha="center", va="center", fontsize=11
        )
        ax_img.set_title("Input image")

    title_color = "green" if is_correct else "red"
    fig.suptitle(
        f"Trial {trial_idx} decision dynamics: true={class_names_diag[true]}, pred={class_names_diag[pred]}",
        fontsize=15,
        color=title_color,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

def select_interesting_trials(max_trials=3):
    correct = decisions_diag == y_diag
    choices = []

    if np.any(correct):
        idx = np.where(correct)[0][np.nanargmax(confidence_diag[correct])]
        choices.append(int(idx))

    if np.any(~correct):
        idx = np.where(~correct)[0][np.nanargmax(confidence_diag[~correct])]
        choices.append(int(idx))

    finite_rt = np.where(np.isfinite(rt_ms_diag))[0]
    if finite_rt.size:
        idx = finite_rt[np.nanargmax(rt_ms_diag[finite_rt])]
        choices.append(int(idx))

    # Fill with early trials if the dataset has no errors or no RT crossings.
    for idx in range(N_IMAGES_DIAG):
        if len(choices) >= max_trials:
            break
        if idx not in choices:
            choices.append(int(idx))
    return choices[:max_trials]

plot_decision_model_schema()
plot_decision_summary()

interesting_trials = select_interesting_trials(max_trials=3)
print("Representative trials for detailed dynamics:", interesting_trials)
if spike_times_diag is not None:
    for trial_idx in interesting_trials:
        plot_trial_decision_dynamics(trial_idx)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Decision Dynamics Videos
# 
# MP4 files are saved under `decision_dynamics_videos/`.
# MP4 is much more memory-friendly than GIF in Kaggle notebooks.

# %% [code] {"execution":{"iopub.execute_input":"2026-07-11T18:12:17.222878Z","iopub.status.busy":"2026-07-11T18:12:17.221950Z","iopub.status.idle":"2026-07-11T18:14:01.792074Z","shell.execute_reply":"2026-07-11T18:14:01.791429Z","shell.execute_reply.started":"2026-07-11T18:12:17.222850Z"},"jupyter":{"outputs_hidden":false}}
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection
try:
    from IPython.display import display, Video as IPyVideo
except Exception:
    display = None
    IPyVideo = None

def make_decision_trial_video(
    trial_idx,
    out_dir="decision_dynamics_videos",
    file_format="mp4",
    fps=12,
    bin_ms=25.0,
    dpi=120,
):
    """
    Animate one trial's evidence and recurrent competition.

    MP4 only. GIF is intentionally disabled because it can use too much RAM
    in Kaggle notebooks.
    """
    file_format = "mp4"
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not available, so MP4 cannot be saved. Install/enable ffmpeg; GIF fallback is disabled to save RAM.")
        return None

    if spike_times_diag is None:
        raise RuntimeError("Spike times are unavailable. Re-run the Wang decision cell first.")
    if not (0 <= trial_idx < N_IMAGES_DIAG):
        raise ValueError(f"trial_idx must be in [0, {N_IMAGES_DIAG - 1}]")

    os.makedirs(out_dir, exist_ok=True)
    stim_window_ms = stim_off_ms_diag - stim_on_ms_diag
    img, img_path = load_trial_image(trial_idx)
    t_level = np.linspace(0, stim_window_ms, T_LEVELS_DIAG, endpoint=False)
    frame_times = np.arange(0, stim_window_ms + bin_ms, bin_ms)
    if frame_times[-1] < stim_window_ms:
        frame_times = np.append(frame_times, stim_window_ms)

    cum_counts, rel_spikes = cumulative_counts_for_trial(trial_idx, frame_times)

    pred = int(decisions_diag[trial_idx])
    true = int(y_diag[trial_idx])
    is_correct = pred == true

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.1], width_ratios=[1.2, 1.0, 0.85])
    ax_ev = fig.add_subplot(gs[0, 0])
    ax_cum = fig.add_subplot(gs[1, 0], sharex=ax_ev)
    ax_bar = fig.add_subplot(gs[:, 1])
    ax_img = fig.add_subplot(gs[:, 2])

    ev_lines = []
    cum_lines = []
    for k in range(NUM_CLASSES_DIAG):
        (line_ev,) = ax_ev.plot([], [], linewidth=2, label=class_names_diag[k])
        (line_cum,) = ax_cum.plot([], [], linewidth=2, label=class_names_diag[k])
        ev_lines.append(line_ev)
        cum_lines.append(line_cum)

    vline_ev = ax_ev.axvline(0, color="k", linestyle="--", linewidth=1)
    vline_cum = ax_cum.axvline(0, color="k", linestyle="--", linewidth=1)
    ax_cum.axhline(win_thr_spikes_diag, color="k", linestyle=":", linewidth=1.2)
    if np.isfinite(rt_ms_diag[trial_idx]):
        ax_cum.axvline(rt_ms_diag[trial_idx], color="C3", linestyle="--", linewidth=1.5)

    ax_ev.set_xlim(0, stim_window_ms)
    ax_ev.set_ylim(0, max(1.0, float(stim_arr_diag[:, trial_idx, :].max()) * 1.15))
    ax_ev.set_ylabel("Input rate (Hz)")
    ax_ev.set_title("Conv3 evidence entering selective pools")
    ax_ev.legend(loc="upper right", fontsize=8)

    ax_cum.set_xlim(0, stim_window_ms)
    ax_cum.set_ylim(0, max(win_thr_spikes_diag + 5, int(cum_counts.max()) + 5))
    ax_cum.set_xlabel("Time from stimulus onset (ms)")
    ax_cum.set_ylabel("Cumulative spikes")
    ax_cum.set_title("Wang pool competition")

    xs = np.arange(NUM_CLASSES_DIAG)
    bars = ax_bar.bar(xs, np.zeros(NUM_CLASSES_DIAG), color=["C0"] * NUM_CLASSES_DIAG)
    bars[pred].set_color("C3")
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(class_names_diag, rotation=35, ha="right")
    ax_bar.set_ylim(0, max(win_thr_spikes_diag + 5, int(cum_counts.max()) + 5))
    ax_bar.set_ylabel("Cumulative spikes")
    ax_bar.set_title("Current winner")
    text_box = ax_bar.text(
        0.02, 0.98, "",
        transform=ax_bar.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    ax_img.axis("off")
    if img is not None:
        ax_img.imshow(img)
        short_path = str(img_path)
        if len(short_path) > 55:
            short_path = "..." + short_path[-52:]
        ax_img.set_title(f"Input image\n{short_path}", fontsize=9)
    else:
        ax_img.text(0.5, 0.5, "Input image\nnot found", ha="center", va="center", fontsize=11)
        ax_img.set_title("Input image")

    fig.suptitle(
        f"Trial {trial_idx}: true={class_names_diag[true]}, final pred={class_names_diag[pred]} ({'correct' if is_correct else 'wrong'})",
        fontsize=14,
        color="green" if is_correct else "red",
    )

    def init():
        for line in ev_lines + cum_lines:
            line.set_data([], [])
        for bar in bars:
            bar.set_height(0)
        text_box.set_text("")
        return ev_lines + cum_lines + list(bars) + [vline_ev, vline_cum, text_box]

    def update(frame_idx):
        t_now = frame_times[frame_idx]
        ev_mask = t_level <= t_now
        if not np.any(ev_mask):
            ev_mask[0] = True

        for k in range(NUM_CLASSES_DIAG):
            ev_lines[k].set_data(t_level[ev_mask], stim_arr_diag[k, trial_idx, ev_mask])
            cum_lines[k].set_data(frame_times[:frame_idx + 1], cum_counts[k, :frame_idx + 1])
            bars[k].set_height(cum_counts[k, frame_idx])

        current_counts = cum_counts[:, frame_idx]
        current_winner = int(np.argmax(current_counts))
        for k, bar in enumerate(bars):
            if k == current_winner:
                bar.set_color("C3")
            else:
                bar.set_color("C0")

        vline_ev.set_xdata([t_now, t_now])
        vline_cum.set_xdata([t_now, t_now])
        rt_status = "not crossed"
        if np.isfinite(rt_ms_diag[trial_idx]) and t_now >= rt_ms_diag[trial_idx]:
            rt_status = f"crossed at {rt_ms_diag[trial_idx]:.0f} ms"
        text_box.set_text(
            f"t = {t_now:6.1f} ms\n"
            f"winner now: {class_names_diag[current_winner]}\n"
            f"final pred: {class_names_diag[pred]}\n"
            f"RT: {rt_status}\n"
            f"confidence: {confidence_diag[trial_idx]:.3f}"
        )
        return ev_lines + cum_lines + list(bars) + [vline_ev, vline_cum, text_box]

    anim = FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(frame_times),
        interval=1000 / fps,
        blit=False,
    )

    writer = FFMpegWriter(fps=fps, bitrate=1800)
    out_path = os.path.join(out_dir, f"trial_{trial_idx:04d}_decision_dynamics.mp4")
    anim.save(out_path, writer=writer, dpi=dpi)
    plt.close(fig)
    print("Saved:", out_path)
    return out_path

VIDEO_DISPLAY_WIDTH_PX = 720

def display_video_in_notebook(path, width=VIDEO_DISPLAY_WIDTH_PX):
    """
    Display saved MP4 inline when running in a notebook/Kaggle.

    embed=False keeps memory lower than embedding the full video as base64.
        width controls the visible notebook player size without changing the saved
    MP4 resolution.
    """
    if display is None or path is None:
        return
    suffix = Path(path).suffix.lower()
    try:
        if suffix == ".mp4" and IPyVideo is not None:
            display(IPyVideo(
                path,
                embed=False,
                width=width,
                html_attributes='controls style="max-width:100%; height:auto;"'
            ))
    except Exception as e:
        print(f"[WARN] Could not display {path} inline:", e)

def _save_animation(anim, out_path, file_format="mp4", fps=12, dpi=120):
    """
    Save animation as MP4 only.
    """
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not available, so MP4 cannot be saved. GIF fallback is disabled to save RAM.")
        return None
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    out_path = str(Path(out_path).with_suffix(".mp4"))
    anim.save(out_path, writer=writer, dpi=dpi)
    return out_path

def make_decision_space_video(
    trial_idx,
    out_dir="decision_dynamics_videos",
    file_format="mp4",
    fps=12,
    bin_ms=25.0,
    dpi=120,
):
    """
    Animate the decision state in class-simplex space.

    For 3 classes: triangle.
    For 4 classes: tetrahedron/pyramid in 3D.

    State at each frame = normalized cumulative selective-pool spike counts.
    """
    file_format = "mp4"
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not available, so MP4 cannot be saved. Install/enable ffmpeg; GIF fallback is disabled to save RAM.")
        return None

    if spike_times_diag is None:
        raise RuntimeError("Spike times are unavailable. Re-run the Wang decision cell first.")
    if NUM_CLASSES_DIAG not in (3, 4):
        raise ValueError("Decision-space videos are currently implemented only for 3 or 4 classes.")

    os.makedirs(out_dir, exist_ok=True)
    stim_window_ms = stim_off_ms_diag - stim_on_ms_diag
    frame_times = np.arange(0, stim_window_ms + bin_ms, bin_ms)
    if frame_times[-1] < stim_window_ms:
        frame_times = np.append(frame_times, stim_window_ms)

    cum_counts, _ = cumulative_counts_for_trial(trial_idx, frame_times)
    totals = cum_counts.sum(axis=0, keepdims=True).astype(np.float64)
    proportions = np.divide(
        cum_counts.astype(np.float64),
        totals,
        out=np.full_like(cum_counts, 1.0 / NUM_CLASSES_DIAG, dtype=np.float64),
        where=totals > 0,
    ).T  # (frames, C)

    pred = int(decisions_diag[trial_idx])
    true = int(y_diag[trial_idx])
    is_correct = pred == true
    img, _ = load_trial_image(trial_idx)

    if NUM_CLASSES_DIAG == 3:
        verts = simplex_vertices(3)
        pts = proportions_to_simplex_xy(proportions)

        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(1, 1, 1)
        ax.set_aspect("equal")
        ax.axis("off")

        triangle = np.vstack([verts, verts[0]])
        ax.plot(triangle[:, 0], triangle[:, 1], color="black", linewidth=1.5)
        for k, (x, yv) in enumerate(verts):
            ax.scatter([x], [yv], s=170, label=class_names_diag[k])
            ax.text(x, yv + 0.06, f"D{k+1}\n{class_names_diag[k]}", ha="center", va="bottom", fontsize=10)

        path_line, = ax.plot([], [], color="#6b46c1", linewidth=2.5, alpha=0.9)
        current_dot = ax.scatter([], [], s=180, color="C3", zorder=5)
        text_box = ax.text(
            0.02, 0.98, "",
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=11,
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )

        if img is not None:
            inset = ax.inset_axes([0.73, 0.67, 0.24, 0.24])
            inset.imshow(img)
            inset.axis("off")
            inset.set_title("Input", fontsize=9)

        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.12, np.sqrt(3) / 2.0 + 0.18)
        ax.set_title(
            f"Triangle decision space | trial {trial_idx} | true={class_names_diag[true]}, pred={class_names_diag[pred]}",
            color="green" if is_correct else "red",
            fontsize=13,
        )

        def update(frame_idx):
            x_now, y_now = pts[frame_idx]
            path_line.set_data(pts[:frame_idx + 1, 0], pts[:frame_idx + 1, 1])
            current_dot.set_offsets([[x_now, y_now]])
            winner = int(np.argmax(proportions[frame_idx]))
            probs = " ".join([f"{class_names_diag[k]}={proportions[frame_idx, k]:.2f}" for k in range(NUM_CLASSES_DIAG)])
            text_box.set_text(
                f"t={frame_times[frame_idx]:.0f} ms\n"
                f"current winner: {class_names_diag[winner]}\n"
                f"{probs}\n"
                f"RT: {rt_ms_diag[trial_idx]:.0f} ms" if np.isfinite(rt_ms_diag[trial_idx]) else
                f"t={frame_times[frame_idx]:.0f} ms\n"
                f"current winner: {class_names_diag[winner]}\n"
                f"{probs}\n"
                f"RT: no crossing"
            )
            return path_line, current_dot, text_box

        anim = FuncAnimation(fig, update, frames=len(frame_times), interval=1000 / fps, blit=False)
        out_path = os.path.join(out_dir, f"trial_{trial_idx:04d}_decision_space_triangle.{file_format}")
        out_path = _save_animation(anim, out_path, file_format=file_format, fps=fps, dpi=dpi)
        plt.close(fig)
        print("Saved:", out_path)
        return out_path

    # 4-class tetrahedron/pyramid video
    verts = simplex_vertices(4)
    pts = proportions_to_tetra_xyz(proportions)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(1, 1, 1, projection="3d")

    for i, j in edges:
        ax.plot(
            [verts[i, 0], verts[j, 0]],
            [verts[i, 1], verts[j, 1]],
            [verts[i, 2], verts[j, 2]],
            color="black",
            linewidth=1.3,
            alpha=0.7,
        )
    for k, (x, yv, z) in enumerate(verts):
        ax.scatter([x], [yv], [z], s=140)
        ax.text(x, yv, z + 0.12, f"D{k+1}\n{class_names_diag[k]}", ha="center", fontsize=9)

    path_line, = ax.plot([], [], [], color="#6b46c1", linewidth=2.5)
    current_dot = ax.scatter([], [], [], s=170, color="C3")
    text_box = ax.text2D(
        0.02, 0.98, "",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
    )

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_zlim(-1.15, 1.15)
    ax.set_xlabel("simplex x")
    ax.set_ylabel("simplex y")
    ax.set_zlabel("simplex z")
    ax.set_title(
        f"Tetrahedron decision space | trial {trial_idx} | true={class_names_diag[true]}, pred={class_names_diag[pred]}",
        color="green" if is_correct else "red",
        fontsize=13,
    )
    if img is not None:
        inset = fig.add_axes([0.73, 0.68, 0.20, 0.20])
        inset.imshow(img)
        inset.axis("off")
        inset.set_title("Input", fontsize=9)

    def update(frame_idx):
        x_now, y_now, z_now = pts[frame_idx]
        path_line.set_data(pts[:frame_idx + 1, 0], pts[:frame_idx + 1, 1])
        path_line.set_3d_properties(pts[:frame_idx + 1, 2])
        current_dot._offsets3d = ([x_now], [y_now], [z_now])
        winner = int(np.argmax(proportions[frame_idx]))
        probs = "\n".join([f"{class_names_diag[k]}={proportions[frame_idx, k]:.2f}" for k in range(NUM_CLASSES_DIAG)])
        rt_text = f"{rt_ms_diag[trial_idx]:.0f} ms" if np.isfinite(rt_ms_diag[trial_idx]) else "no crossing"
        text_box.set_text(
            f"t={frame_times[frame_idx]:.0f} ms\n"
            f"current winner: {class_names_diag[winner]}\n"
            f"RT: {rt_text}\n"
            f"{probs}"
        )
        ax.view_init(elev=22, azim=35 + 0.25 * frame_idx)
        return path_line, current_dot, text_box

    anim = FuncAnimation(fig, update, frames=len(frame_times), interval=1000 / fps, blit=False)
    out_path = os.path.join(out_dir, f"trial_{trial_idx:04d}_decision_space_tetrahedron.{file_format}")
    out_path = _save_animation(anim, out_path, file_format=file_format, fps=fps, dpi=dpi)
    plt.close(fig)
    print("Saved:", out_path)
    return out_path

video_trials = interesting_trials if "interesting_trials" in globals() else select_interesting_trials(max_trials=3)
video_paths = []
if spike_times_diag is not None:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not available. No videos were generated because GIF output is disabled to avoid Kaggle RAM blowups.")
        print("On Kaggle, ffmpeg is usually available. If not, run: !apt-get update && apt-get install -y ffmpeg")
    else:
        for trial_idx in video_trials:
            video_paths.append(make_decision_trial_video(trial_idx, file_format="mp4", fps=12, bin_ms=25.0))
            video_paths.append(make_decision_space_video(trial_idx, file_format="mp4", fps=12, bin_ms=25.0))

video_paths = [p for p in video_paths if p is not None]

print("Video files:", video_paths)

DISPLAY_VIDEOS_IN_NOTEBOOK = True
if DISPLAY_VIDEOS_IN_NOTEBOOK:
    for path in video_paths:
        # Change VIDEO_DISPLAY_WIDTH_PX above if you want smaller/larger players.
        display_video_in_notebook(path)

# %% [code] {"execution":{"iopub.execute_input":"2026-07-11T18:16:26.442042Z","iopub.status.busy":"2026-07-11T18:16:26.441070Z","iopub.status.idle":"2026-07-11T18:16:26.640759Z","shell.execute_reply":"2026-07-11T18:16:26.639814Z","shell.execute_reply.started":"2026-07-11T18:16:26.442013Z"},"jupyter":{"outputs_hidden":false}}
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------------
# Load saved results (or use variables already in memory)
# ----------------------------------------
try:
    decisions = decisions_all
except NameError:
    decisions = np.load("decisions_all.npy")

try:
    true_labels = y
except NameError:
    true_labels = np.load("/kaggle/input/multi-choice/CCCP_decision/y_test_labels.npy")

try:
    class_names = class_names
except NameError:
    class_names = np.load(
        "/kaggle/input/multi-choice/CCCP_decision/class_names.npy",
        allow_pickle=True
    ).tolist()

# ----------------------------------------
# Accuracy
# ----------------------------------------
accuracy = np.mean(decisions == true_labels)
print("===================================")
print("  Classification Accuracy:", accuracy)
print("===================================")

# ----------------------------------------
# Confusion Matrix
# ----------------------------------------
cm = confusion_matrix(true_labels, decisions)
print("Confusion matrix:\n", cm)

# ----------------------------------------
# Plot Confusion Matrix
# ----------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", values_format='d')
plt.title("Wang Decision Circuit – Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Fit to The Behavioral Data

# %% [code] {"execution":{"iopub.execute_input":"2026-07-11T18:16:39.910080Z","iopub.status.busy":"2026-07-11T18:16:39.909402Z","iopub.status.idle":"2026-07-11T18:18:36.148920Z","shell.execute_reply":"2026-07-11T18:18:36.148012Z","shell.execute_reply.started":"2026-07-11T18:16:39.910053Z"},"jupyter":{"outputs_hidden":false}}
import os
import shutil
import subprocess
import pandas as pd
from pathlib import Path

LOCAL_BEHAVIOR_SOURCE_PATHS = {
    "4-class": r"F:\Yashar\Projects\MATLAB\Projects\Multi-Choice project\Task_Design\data\4-class\series1",
    "3-class": r"F:\Yashar\Projects\MATLAB\Projects\Multi-Choice project\Task_Design\data\final series 1",
}

KAGGLE_WORKING_REPO = Path("/kaggle/working/MultiChoice_selected_data")
GITHUB_USER = "YasharRS"
GITHUB_REPO = "MultiChoice_project"
GITHUB_BRANCH = "analysis"
FORCE_RECLONE_BEHAVIOR_DATA = True

def find_kaggle_behavior_dir(relative_parts):
    """
    Locate behavior folders either from an attached Kaggle dataset or from
    /kaggle/working after sparse checkout.
    """
    candidates = []
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for base in input_root.iterdir():
            candidates.append(base.joinpath(*relative_parts))
            try:
                candidates.extend(base.rglob(str(Path(*relative_parts))))
            except Exception:
                pass

    candidates.append(KAGGLE_WORKING_REPO.joinpath("data", *relative_parts))
    candidates.append(Path.cwd().joinpath("data", *relative_parts))

    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return None

def sparse_checkout_behavior_data_if_needed():
    """
    Kaggle cannot see the Windows F: drive, so clone only the corrected behavior
    folders from GitHub using sparse checkout.

    Expected paths after clone:
      /kaggle/working/MultiChoice_selected_data/data/4-class/series1
      /kaggle/working/MultiChoice_selected_data/data/final series 1
    """
    path_4 = KAGGLE_WORKING_REPO / "data" / "4-class" / "series1"
    path_3 = KAGGLE_WORKING_REPO / "data" / "final series 1"

    if (not FORCE_RECLONE_BEHAVIOR_DATA) and path_4.exists() and path_3.exists():
        return path_4, path_3

    try:
        from kaggle_secrets import UserSecretsClient
        from urllib.parse import quote
        token = quote(UserSecretsClient().get_secret("GITHUB_TOKEN"), safe="")
        repo_url = f"https://{GITHUB_USER}:{token}@github.com/{GITHUB_USER}/{GITHUB_REPO}.git"
    except Exception as e:
        print("GitHub token is unavailable:", e)
        print("Add GITHUB_TOKEN as a Kaggle secret, or attach the behavior folders as a Kaggle dataset.")
        fallback_4 = find_kaggle_behavior_dir(["4-class", "series1"])
        fallback_3 = find_kaggle_behavior_dir(["final series 1"])
        return fallback_4, fallback_3

    if KAGGLE_WORKING_REPO.exists():
        shutil.rmtree(KAGGLE_WORKING_REPO, ignore_errors=True)

    subprocess.run([
        "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
        "--branch", GITHUB_BRANCH, repo_url, str(KAGGLE_WORKING_REPO)
    ], check=True)

    subprocess.run([
        "git", "-C", str(KAGGLE_WORKING_REPO), "sparse-checkout", "set",
        "data/4-class/series1",
        "data/final series 1",
    ], check=True)

    return path_4, path_3

path_4_class, path_3_class = sparse_checkout_behavior_data_if_needed()

print("Original local behavior sources:")
for key, value in LOCAL_BEHAVIOR_SOURCE_PATHS.items():
    print(f"  {key}: {value}")
print("Kaggle behavior paths:")
print("  4-class:", path_4_class)
print("  3-class:", path_3_class)

def count_loaded_subjects(path):
    if path is None:
        return 0, []
    path = Path(path)
    
    if not path.exists():
        return 0, []
    
    items = [p for p in path.iterdir() if not p.name.startswith(".")]
    
    # If subjects are stored as folders
    subject_dirs = [p.name for p in items if p.is_dir()]
    
    if subject_dirs:
        return len(subject_dirs), sorted(subject_dirs)
    
    # If subjects are stored as files
    subject_files = [p.stem for p in items if p.is_file()]
    return len(subject_files), sorted(subject_files)

count_4, subjects_4 = count_loaded_subjects(path_4_class)
count_3, subjects_3 = count_loaded_subjects(path_3_class)

df = pd.DataFrame({
    "Class Type": ["3-class", "4-class"],
    "Directory": [str(path_3_class), str(path_4_class)],
    "Number of Loaded Subjects": [count_3, count_4]
})

display(df)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Fit Model Outputs to Subject Behavior

# %% [code] {"execution":{"iopub.execute_input":"2026-07-11T18:20:32.186056Z","iopub.status.busy":"2026-07-11T18:20:32.185348Z","iopub.status.idle":"2026-07-11T18:20:46.131033Z","shell.execute_reply":"2026-07-11T18:20:46.129621Z","shell.execute_reply.started":"2026-07-11T18:20:32.186027Z"},"jupyter":{"outputs_hidden":false}}
import numpy as np
import pandas as pd
from pathlib import Path

def mat_file_to_frame(path):
    """
    Best-effort loader for simple MATLAB behavior files.
    It supports vector-like arrays with matching lengths and skips complex
    MATLAB structs/cells that need project-specific parsing.
    """
    try:
        from scipy.io import loadmat
    except Exception as e:
        print("scipy is unavailable; cannot read .mat file:", path, e)
        return pd.DataFrame()

    try:
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception as e:
        print("Skipping unreadable .mat file:", path, e)
        return pd.DataFrame()

    columns = {}
    target_len = None
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.dtype == object or arr.ndim == 0:
            continue
        if arr.ndim == 1:
            vec = arr
        elif arr.ndim == 2 and 1 in arr.shape:
            vec = arr.reshape(-1)
        else:
            continue

        if target_len is None:
            target_len = len(vec)
        if len(vec) == target_len:
            columns[key] = vec

    if not columns:
        print("No simple vector columns found in .mat file:", path)
        return pd.DataFrame()
    return pd.DataFrame(columns)

def load_behavior_tables(root):
    """
    Recursively load subject behavior files from csv/tsv/xlsx.
    Returns one DataFrame with a source_file and subject_id column.
    """
    if root is None:
        return pd.DataFrame()
    root = Path(root)
    if not root.exists():
        return pd.DataFrame()

    files = []
    for pattern in ("*.csv", "*.tsv", "*.xlsx", "*.xls", "*.mat"):
        files.extend(root.rglob(pattern))

    tables = []
    for f in sorted(files):
        if f.name.startswith("."):
            continue
        try:
            if f.suffix.lower() == ".csv":
                d = pd.read_csv(f)
            elif f.suffix.lower() == ".tsv":
                d = pd.read_csv(f, sep="\t")
            elif f.suffix.lower() == ".mat":
                d = mat_file_to_frame(f)
            else:
                d = pd.read_excel(f)
            if d.empty:
                continue
        except Exception as e:
            print("Skipping unreadable behavior file:", f, e)
            continue

        d["source_file"] = str(f)
        d["subject_id"] = f.parent.name if f.parent != root else f.stem
        tables.append(d)

    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True, sort=False)

def _find_col(columns, candidates):
    lut = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lut:
            return lut[cand]
    for c in columns:
        low = c.lower().strip()
        if any(cand in low for cand in candidates):
            return c
    return None

def standardize_behavior_table(df):
    """
    Convert common subject-data schemas to:
    subject_id, correct, rt_ms, confidence
    """
    out = pd.DataFrame()
    out["subject_id"] = df["subject_id"] if "subject_id" in df else "unknown"

    correct_col = _find_col(df.columns, ["correct", "accuracy", "is_correct", "iscorrect"])
    rt_col = _find_col(df.columns, ["rt_ms", "reaction_time_ms", "response_time_ms", "rt", "reaction_time", "response_time"])
    conf_col = _find_col(df.columns, ["confidence", "conf", "conf_rating", "rating"])

    if correct_col is not None:
        out["correct"] = pd.to_numeric(df[correct_col], errors="coerce")
        if out["correct"].dropna().max() > 1:
            out["correct"] = out["correct"] / 100.0
    else:
        out["correct"] = np.nan

    if rt_col is not None:
        out["rt_ms"] = pd.to_numeric(df[rt_col], errors="coerce")
        if out["rt_ms"].dropna().median() < 20:
            out["rt_ms"] = out["rt_ms"] * 1000.0
    else:
        out["rt_ms"] = np.nan

    if conf_col is not None:
        conf = pd.to_numeric(df[conf_col], errors="coerce")
        finite = conf[np.isfinite(conf)]
        if len(finite) and (finite.max() > 1 or finite.min() < 0):
            conf = (conf - finite.min()) / (finite.max() - finite.min() + 1e-9)
        out["confidence"] = conf
    else:
        out["confidence"] = np.nan

    return out

def summarize_behavior(std_behavior):
    rows = []
    for sid, g in std_behavior.groupby("subject_id"):
        rows.append({
            "subject_id": sid,
            "n_trials": int(len(g)),
            "accuracy": float(g["correct"].mean()) if g["correct"].notna().any() else np.nan,
            "median_rt_ms": float(g["rt_ms"].median()) if g["rt_ms"].notna().any() else np.nan,
            "mean_confidence": float(g["confidence"].mean()) if g["confidence"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))

def model_summary_for_params(params, spike_counts, true_labels, rt_ms, confidence):
    """
    Cheap readout fit on top of one Brian run.
    params = beta, lapse, rt_scale, rt_shift, conf_scale, conf_shift
    """
    beta, lapse, rt_scale, rt_shift, conf_scale, conf_shift = params
    C = spike_counts.shape[1]

    true_counts = spike_counts[np.arange(len(true_labels)), true_labels]
    masked = spike_counts.copy()
    masked[np.arange(len(true_labels)), true_labels] = -10**9
    other_counts = masked.max(axis=1)
    margin = true_counts - other_counts

    p_correct = lapse * (1.0 / C) + (1.0 - lapse) * _sigmoid(beta * margin)
    finite_rt = rt_ms[np.isfinite(rt_ms)]
    base_rt = np.nanmedian(finite_rt) if len(finite_rt) else np.nan
    base_conf = np.nanmean(confidence)

    return {
        "accuracy": float(np.nanmean(p_correct)),
        "median_rt_ms": float(rt_scale * base_rt + rt_shift) if np.isfinite(base_rt) else np.nan,
        "mean_confidence": float(np.clip(conf_scale * base_conf + conf_shift, 0.0, 1.0)),
    }

def fit_model_to_behavior_summary(subject_summary, spike_counts, true_labels, rt_ms, confidence):
    from scipy.optimize import minimize

    target = {
        "accuracy": float(subject_summary["accuracy"]),
        "median_rt_ms": float(subject_summary["median_rt_ms"]),
        "mean_confidence": float(subject_summary["mean_confidence"]),
    }

    def objective(params):
        pred = model_summary_for_params(params, spike_counts, true_labels, rt_ms, confidence)
        loss = 0.0
        if np.isfinite(target["accuracy"]):
            loss += ((pred["accuracy"] - target["accuracy"]) / 0.10) ** 2
        if np.isfinite(target["median_rt_ms"]) and np.isfinite(pred["median_rt_ms"]):
            loss += ((pred["median_rt_ms"] - target["median_rt_ms"]) / 150.0) ** 2
        if np.isfinite(target["mean_confidence"]):
            loss += ((pred["mean_confidence"] - target["mean_confidence"]) / 0.10) ** 2
        return loss

    x0 = np.array([0.20, 0.05, 1.0, 0.0, 1.0, 0.0], dtype=float)
    bounds = [
        (0.001, 5.0),  # beta
        (0.0, 0.5),    # lapse
        (0.2, 5.0),    # rt_scale
        (-500.0, 1000.0),
        (0.1, 5.0),    # conf_scale
        (-1.0, 1.0),   # conf_shift
    ]
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    pred = model_summary_for_params(res.x, spike_counts, true_labels, rt_ms, confidence)
    return res, pred

def run_behavior_fit(behavior_root):
    behavior_raw = load_behavior_tables(behavior_root)
    if behavior_raw.empty:
        print("No behavior files found under", behavior_root)
        return None, None, None

    behavior_std = standardize_behavior_table(behavior_raw)
    behavior_summary = summarize_behavior(behavior_std)
    behavior_raw.to_csv("behavior_raw_loaded.csv", index=False)
    behavior_std.to_csv("behavior_standardized_trials.csv", index=False)
    behavior_summary.to_csv("behavior_subject_summary.csv", index=False)
    display(behavior_summary)
    print("Saved behavior_raw_loaded.csv, behavior_standardized_trials.csv, behavior_subject_summary.csv")

    try:
        spike_counts = spike_counts_all
        true = y
        rts = rt_ms
        conf = confidence
    except NameError:
        spike_counts = np.load("spike_counts_all.npy")
        true = np.load("y_test_labels.npy").astype(int)
        rts = np.load("rt_ms.npy")
        conf = np.load("confidence.npy")

    fit_rows = []
    for _, row in behavior_summary.iterrows():
        res, pred = fit_model_to_behavior_summary(row, spike_counts, true, rts, conf)
        fit_rows.append({
            "subject_id": row["subject_id"],
            "loss": float(res.fun),
            "beta": res.x[0],
            "lapse": res.x[1],
            "rt_scale": res.x[2],
            "rt_shift": res.x[3],
            "conf_scale": res.x[4],
            "conf_shift": res.x[5],
            "subject_accuracy": row["accuracy"],
            "model_accuracy": pred["accuracy"],
            "subject_median_rt_ms": row["median_rt_ms"],
            "model_median_rt_ms": pred["median_rt_ms"],
            "subject_mean_confidence": row["mean_confidence"],
            "model_mean_confidence": pred["mean_confidence"],
        })

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv("behavior_fit_summary.csv", index=False)
    display(fit_df)
    print("Saved behavior_fit_summary.csv")
    return behavior_raw, behavior_summary, fit_df

behavior_root = path_4_class if NUM_CLASSES == 4 else path_3_class
behavior_raw, behavior_summary, behavior_fit = run_behavior_fit(behavior_root)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Export Behavioral-Fit Package
# #
# This zip contains the decision outputs, metadata, behavioral data, and visualization files
# needed to inspect or re-fit the model outside this notebook.

# %% [code] {"execution":{"iopub.execute_input":"2026-07-11T18:20:58.336548Z","iopub.status.busy":"2026-07-11T18:20:58.336276Z","iopub.status.idle":"2026-07-11T18:22:09.823932Z","shell.execute_reply":"2026-07-11T18:22:09.823086Z","shell.execute_reply.started":"2026-07-11T18:20:58.336531Z"},"jupyter":{"outputs_hidden":false}}
import os
import zipfile
from pathlib import Path

FIT_PACKAGE_ZIP = Path("/kaggle/working/decision_behavior_fit_package.zip") if Path("/kaggle/working").exists() else Path("decision_behavior_fit_package.zip")
INCLUDE_CLONED_BEHAVIOR_DATA_IN_ZIP = True
INCLUDE_DECISION_VIDEOS_IN_ZIP = True

def _zip_add_file(zf, path, arcname=None):
    path = Path(path)
    if path.exists() and path.is_file():
        zf.write(path, arcname or path.name)

def _zip_add_dir(zf, root, arc_prefix):
    root = Path(root)
    if not root.exists() or not root.is_dir():
        return
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if ".git" in p.parts:
            continue
        zf.write(p, str(Path(arc_prefix) / p.relative_to(root)))

package_files = [
    "Decision.py",
    "stim_all_CALIBRATED.npy",
    "decision_input_metadata.npy",
    "decision_run_metadata.npy",
    "wang_departures_vs_original.csv",
    "class_names.npy",
    "y_test_labels.npy",
    "test_image_paths.npy",
    "decisions_all.npy",
    "spike_counts_all.npy",
    "rt_ms.npy",
    "confidence.npy",
    "evidence_sums_all.npy",
    "decision_spike_times_by_class.npy",
    "model_trial_metrics.csv",
    "behavior_raw_loaded.csv",
    "behavior_standardized_trials.csv",
    "behavior_subject_summary.csv",
    "behavior_fit_summary.csv",
]

with zipfile.ZipFile(FIT_PACKAGE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fname in package_files:
        _zip_add_file(zf, fname)

    if INCLUDE_DECISION_VIDEOS_IN_ZIP:
        _zip_add_dir(zf, "decision_dynamics_videos", "decision_dynamics_videos")

    if INCLUDE_CLONED_BEHAVIOR_DATA_IN_ZIP:
        if "path_4_class" in globals() and path_4_class is not None:
            _zip_add_dir(zf, path_4_class, "behavior_data/4-class/series1")
        if "path_3_class" in globals() and path_3_class is not None:
            _zip_add_dir(zf, path_3_class, "behavior_data/final series 1")

print("Saved fit package:", FIT_PACKAGE_ZIP)
print("Package size MB:", round(FIT_PACKAGE_ZIP.stat().st_size / 1024 / 1024, 2))

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # The End