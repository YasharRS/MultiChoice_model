# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Vision Module

# %% [code] {"execution":{"iopub.status.busy":"2026-07-11T15:40:57.964001Z","iopub.execute_input":"2026-07-11T15:40:57.964618Z","iopub.status.idle":"2026-07-11T15:42:33.909668Z","shell.execute_reply.started":"2026-07-11T15:40:57.964553Z","shell.execute_reply":"2026-07-11T15:42:33.908695Z"},"jupyter":{"outputs_hidden":false}}
###################################################################################
# Reimplementation of the Digit Recognition Experiment Performed in:              #
# https://www.sciencedirect.com/science/article/pii/S0893608017302903             #
#                                                                                 #
# Reference:                                                                      #
# visionmodule, Saeed Reza, et al.                                                #
# "STDP-based spiking deep convolutional neural networks for object recognition." #
# Neural Networks 99 (2018): 56-67.                                               #
#                                                                                 #
###################################################################################

!pip install git+https://github.com/miladmozafari/SpykeTorch.git

import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"   
os.environ["CUDA_VISIBLE_DEVICES"]="0"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torch.nn.parameter import Parameter
import torchvision
import numpy as np
from SpykeTorch import snn
from SpykeTorch import functional as sf
from SpykeTorch import visualization as vis
from SpykeTorch import utils
from torchvision import transforms

use_cuda = True

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Architecture

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# TODO: 
# show the best parameters for each class or add a function to handle this.

# %% [code] {"execution":{"iopub.status.busy":"2026-07-11T15:42:33.911090Z","iopub.execute_input":"2026-07-11T15:42:33.911442Z","iopub.status.idle":"2026-07-11T15:42:33.929525Z","shell.execute_reply.started":"2026-07-11T15:42:33.911411Z","shell.execute_reply":"2026-07-11T15:42:33.928819Z"}}
class visionmoduleETHSELECTED(nn.Module):
    def __init__(self):
        super(visionmoduleETHSELECTED, self).__init__()

        # -------- convs (channels & kernels per paper) --------
        self.conv1 = snn.Convolution(2,   4,   5, 0.8, 0.05)  # in = ON/off DoG (2 ch)
        self.conv2 = snn.Convolution(4,   400, 16, 0.8, 0.05)
        self.conv3 = snn.Convolution(400, 400, 5, 0.8, 0.05)

        # thresholds used during TRAINING (paper: 10, 60, 2)
        self.conv1_t = 10
        self.conv2_t = 60
        self.conv3_t = 2

        # k-WTA (paper uses k,r; typical values below are safe defaults)
        self.k1, self.r1 = 5, 3
        self.k2, self.r2 = 8, 1
        self.k3, self.r3 = 8, 1

        # STDP (a+, a-)
        self.stdp1 = snn.STDP(self.conv1, (0.000004, -0.000003))
        self.stdp2 = snn.STDP(self.conv2, (0.00004, -0.00003))
        self.stdp3 = snn.STDP(self.conv3, (0.0004, -0.0003))
        self.max_ap = Parameter(torch.tensor([0.15]))

        # training context for STDP
        self.ctx = {"input_spikes": None, "potentials": None, "output_spikes": None, "winners": None}
        self.spk_cnt1 = self.spk_cnt2 = self.spk_cnt3 = 0

    def save_data(self, input_spike, potentials, output_spikes, winners):
        self.ctx["input_spikes"] = input_spike
        self.ctx["potentials"] = potentials
        self.ctx["output_spikes"] = output_spikes
        self.ctx["winners"] = winners

# --------------------- TRAINING (layer-wise) ---------------------
    def forward(self, input, max_layer):
        
        input = sf.pad(input.float(), (2,2,2,2), 0)
        
        if self.training:

            # ----- Conv1 -----
            pot = self.conv1(input)
            spk, pot = sf.fire(pot, self.conv1_t, True)
            if max_layer == 1:
                self.spk_cnt1 += 1
                if self.spk_cnt1 >= 500:
                    self.spk_cnt1 = 0
                    ap = torch.tensor(self.stdp1.learning_rate[0][0].item(), device=self.stdp1.learning_rate[0][0].device) * 2
                    ap = torch.min(ap, self.max_ap)
                    an = ap * -0.75
                    self.stdp1.update_all_learning_rate(ap.item(), an.item())
                pot = sf.pointwise_inhibition(pot)
                spk = pot.sign()
                winners = sf.get_k_winners(pot, self.k1, self.r1, spk)
                self.save_data(input, pot, spk, winners)
                return spk, pot
                
            # pool1
            spk_in = sf.pad(sf.pooling(spk, 7, 6), (1,1,1,1))

            # ----- Conv2 -----
            pot = self.conv2(spk_in)
            spk, pot = sf.fire(pot, self.conv2_t, True)
            if max_layer == 2:
                self.spk_cnt2 += 1
                if self.spk_cnt2 >= 500:
                    self.spk_cnt2 = 0
                    ap = torch.tensor(self.stdp2.learning_rate[0][0].item(), device=self.stdp2.learning_rate[0][0].device) * 2
                    ap = torch.min(ap, self.max_ap)
                    an = ap * -0.75
                    self.stdp2.update_all_learning_rate(ap.item(), an.item())
                pot = sf.pointwise_inhibition(pot)
                spk = pot.sign()
                winners = sf.get_k_winners(pot, self.k2, self.r2, spk)
                self.save_data(spk_in, pot, spk, winners)
                return spk, pot
                
            # pool2
            spk_in = sf.pad(sf.pooling(spk, 2, 2), (2,2,2,2))
            
            # ----- Conv3 -----
            pot = self.conv3(spk_in)
            spk, pot = sf.fire(pot, self.conv3_t, True)
            if max_layer == 3:
                self.spk_cnt3 += 1
                if self.spk_cnt3 >= 500:
                    self.spk_cnt3 = 0
                    ap = torch.tensor(self.stdp3.learning_rate[0][0].item(), device=self.stdp3.learning_rate[0][0].device) * 2
                    ap = torch.min(ap, self.max_ap)
                    an = ap * -0.75
                    self.stdp3.update_all_learning_rate(ap.item(), an.item())
                pot = sf.pointwise_inhibition(pot)
                spk = pot.sign()
                winners = sf.get_k_winners(pot, self.k3, self.r3, spk)
                self.save_data(spk_in, pot, spk, winners)
                return spk, pot
            
            # If someone calls with max_layer>3, just return pooled spikes for completeness
            spk_out = sf.pooling(spk, 2, 2, 1)
            return spk_out
        
        # --------------------- CLASSIFICATION (eval) ---------------------
        else:
            
            pot = self.conv1(input)
            spk, pot = sf.fire(pot, self.conv1_t, True)
            if max_layer == 1:
                return spk, pot

            # After Conv1: pool 7x7 stride 6 (paper)
            x2 = sf.pad(sf.pooling(spk, 7, 6), (1,1,1,1))

            pot = self.conv2(x2)
            spk, pot = sf.fire(pot, self.conv2_t, True)
            if max_layer == 2:
                return spk, pot

            # After Conv2: pool 2x2 stride 2 (paper)
            x3 = sf.pad(sf.pooling(spk, 2, 2), (2,2,2,2))

            # Conv3: do NOT fire at eval; use potentials and global max over H,W
            pot = self.conv3(x3)
            feat = pot.amax(dim=(-2, -1))  # shape: (C3,) or (B,C3)
            return feat

    def stdp(self, layer_idx):
        if layer_idx == 1:
            self.stdp1(self.ctx["input_spikes"], self.ctx["potentials"], self.ctx["output_spikes"], self.ctx["winners"])
        if layer_idx == 2:
            self.stdp2(self.ctx["input_spikes"], self.ctx["potentials"], self.ctx["output_spikes"], self.ctx["winners"])
        if layer_idx == 3:
            self.stdp3(self.ctx["input_spikes"], self.ctx["potentials"], self.ctx["output_spikes"], self.ctx["winners"])

# %% [code] {"jupyter":{"source_hidden":true},"execution":{"iopub.status.busy":"2026-07-11T15:42:33.930395Z","iopub.execute_input":"2026-07-11T15:42:33.930738Z","iopub.status.idle":"2026-07-11T15:42:33.979157Z","shell.execute_reply.started":"2026-07-11T15:42:33.930714Z","shell.execute_reply":"2026-07-11T15:42:33.978333Z"}}
def train_unsupervise(network, data, layer_idx):
    network.train()
    for i in range(len(data)):
        data_in = data[i]
        if use_cuda:
            data_in = data_in.cuda()
        network(data_in, layer_idx)
        network.stdp(layer_idx)

def test(network, data, target, layer_idx):
    network.eval()
    ans, t = [None]*len(data), [None]*len(data)
    with torch.no_grad():
        for i in range(len(data)):
            x = data[i].cuda() if use_cuda else data[i]
            out = network(x, layer_idx)   # at L3 in eval: already a 1D/2D feature vector
            y = out if out.ndim == 1 else out.squeeze(0)
            ans[i] = y.reshape(-1).cpu().numpy()
            t[i]   = target[i]
    return np.array(ans), np.array(t)

class S1Transform:
    def __init__(self, filter, timesteps=30, out_size=None):
        self.to_tensor = transforms.ToTensor()
        self.filter = filter
        self.temporal_transform = utils.Intensity2Latency(timesteps)
        self.resize = transforms.Resize((out_size, out_size)) if out_size else None
        self.cnt = 0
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

        
kernels = [utils.DoGKernel(7,1,2),
           utils.DoGKernel(7,2,1)]

filter = utils.Filter(kernels, padding = 6, thresholds = 50)
s1 = S1Transform(filter)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Model Schema and Important Parameters

# %% [code] {"execution":{"iopub.status.busy":"2026-07-11T15:42:33.980749Z","iopub.execute_input":"2026-07-11T15:42:33.981279Z","iopub.status.idle":"2026-07-11T15:42:34.888274Z","shell.execute_reply.started":"2026-07-11T15:42:33.981261Z","shell.execute_reply":"2026-07-11T15:42:34.887474Z"},"jupyter":{"source_hidden":true}}
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def plot_model_schema():
    """
    Visual summary of the preprocessing, STDP convolutional stack, and
    downstream feature/classifier path used in this experiment.
    """
    stages = [
        ("Input image", "RGB/gray ETH image"),
        ("S1 / DoG", "gray -> DoG\n2 channels\npadding=6\nthreshold=50"),
        ("Latency spikes", "Intensity2Latency\nT=30\nbinary spikes"),
        ("Model input", "zero pad\n(2,2,2,2)"),
        ("Conv1 + STDP", "2 -> 4\nk=5\nthr=10\nWTA k=5,r=3"),
        ("Pool1", "7x7\nstride=6\npad=1"),
        ("Conv2 + STDP", "4 -> 400\nk=16\nthr=60\nWTA k=8,r=1"),
        ("Pool2", "2x2\nstride=2\npad=2"),
        ("Conv3 + STDP", "400 -> 400\nk=5\nthr=2\nWTA k=8,r=1"),
        ("Features", "Conv3 potentials\ntime reduce\nspatial global max\n400-D"),
        ("Classifier", "Linear SVM\nLogReg"),
    ]

    fig, ax = plt.subplots(figsize=(22, 4.8))
    ax.set_xlim(0, len(stages))
    ax.set_ylim(0, 1)
    ax.axis("off")

    colors = [
        "#f3f4f6", "#dbeafe", "#e0f2fe", "#fef3c7", "#dcfce7",
        "#f3f4f6", "#dcfce7", "#f3f4f6", "#dcfce7", "#fae8ff", "#fee2e2",
    ]

    for i, ((title, detail), color) in enumerate(zip(stages, colors)):
        x, y, w, h = i + 0.08, 0.25, 0.84, 0.5
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.03",
            linewidth=1.2,
            edgecolor="#374151",
            facecolor=color,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=10, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.38, detail, ha="center", va="center",
                fontsize=8)
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(i + 1.03, 0.5),
                xytext=(i + 0.93, 0.5),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#374151"),
            )

    ax.set_title("Vision Module Pipeline: DoG Spikes -> STDP Conv Stack -> Classical Classifier",
                 fontsize=14, fontweight="bold", pad=16)
    plt.tight_layout()
    plt.show()

def plot_model_parameter_summary():
    """
    Compact table of the important fixed hyperparameters currently used by
    visionmoduleETHSELECTED and S1Transform.
    """
    rows = [
        ["Preprocess", "grayscale", "convert non-L images to L"],
        ["Preprocess", "pixel scale", "ToTensor() * 255"],
        ["DoG", "kernels", "DoGKernel(7,1,2), DoGKernel(7,2,1)"],
        ["DoG", "padding / threshold", "padding=6, thresholds=50"],
        ["S1 latency", "timesteps", "30"],
        ["S1 output", "shape idea", "(T, 2, H, W) binary spikes"],
        ["Model input", "padding", "sf.pad(input, (2,2,2,2), 0)"],
        ["Conv1", "channels / kernel / threshold", "2 -> 4, kernel=5, threshold=10"],
        ["Conv1 STDP", "a+ / a-", "0.000004 / -0.000003"],
        ["Conv1 WTA", "k / r", "5 / 3"],
        ["Pool1", "kernel / stride / pad", "7 / 6 / 1"],
        ["Conv2", "channels / kernel / threshold", "4 -> 400, kernel=16, threshold=60"],
        ["Conv2 STDP", "a+ / a-", "0.00004 / -0.00003"],
        ["Conv2 WTA", "k / r", "8 / 1"],
        ["Pool2", "kernel / stride / pad", "2 / 2 / 2"],
        ["Conv3", "channels / kernel / threshold", "400 -> 400, kernel=5, threshold=2"],
        ["Conv3 STDP", "a+ / a-", "0.0004 / -0.0003"],
        ["Conv3 WTA", "k / r", "8 / 1"],
        ["Learning rate cap", "max a+", "0.15"],
        ["Official features", "classifier input", "Conv3 global max, 400-D"],
    ]

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Part", "Parameter", "Value"],
        loc="center",
        cellLoc="left",
        colLoc="left",
        colWidths=[0.18, 0.28, 0.54],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if row == 0:
            cell.set_facecolor("#111827")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f9fafb")
        else:
            cell.set_facecolor("white")

    ax.set_title("Important Model and Preprocessing Parameters", fontsize=14, fontweight="bold", pad=18)
    plt.tight_layout()
    plt.show()

plot_model_schema()
plot_model_parameter_summary()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Dataset

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:42:34.889229Z","iopub.execute_input":"2026-07-11T15:42:34.889623Z","iopub.status.idle":"2026-07-11T15:42:39.920223Z","shell.execute_reply.started":"2026-07-11T15:42:34.889564Z","shell.execute_reply":"2026-07-11T15:42:39.919558Z"}}
# ================== Select dataset ==================
from torchvision.datasets import ImageFolder
from SpykeTorch import utils as sp_utils
from torch.utils.data import DataLoader

# ---- CONFIG: choose which experiment you are running ----
DATASET_MODE   = "4class"   # "2class", "3class", or "4class"
USE_NOISY_TEST = False      # only relevant for the 3-class experiment

def build_eth_datasets(mode: str, use_noisy_test: bool = False):
    """
    Returns:
      ETH_train  = CacheDataset(ImageFolder(..., transform=s1))
      ETH_test   = CacheDataset(ImageFolder(..., transform=s1))
      class_names: list of class names in label order
    """
    if mode == "2class":
        # ETH-80 2-class split
        train_dir = "/kaggle/input/eth-animal/2-class/2-class/final_task_train"
        test_dir  = "/kaggle/input/eth-animal/2-class/2-class/final_task_test"
        # adjust according to your actual folder names
        class_names = ["car", "cow"]

    elif mode == "3class":
        # ETH-80 3-class split
        train_dir = "/kaggle/input/datasets/yasharrs/eth-animal/3-class_sim/3-class_sim/train"
        if use_noisy_test:
            # noisy test set
            test_dir = "/kaggle/input/datasets/yasharrs/eth-animal/3-class_sim/3-class_sim/test"
        else:
            # (put the clean 3-class test path here if you have it)
            test_dir = "/kaggle/input/eth-animal/ETH_final/final_task_test"
        class_names = ["cow", "dog", "horse"]

    elif mode == "4class":
        # ETH-80 4-class split
        train_dir = "/kaggle/input/datasets/yasharrs/eth-animal/4-class/4-class/train"
        if use_noisy_test:
            # noisy test set
            test_dir = "/kaggle/input/datasets/yasharrs/eth-animal/4-class/4-class/test_noisy"
        else:
            # (put the clean 3-class test path here if you have it)
            test_dir = "/kaggle/input/datasets/yasharrs/eth-animal/4-class/4-class/test"
            
        class_names = ["car", "cow", "cup", "pear"]

    else:
        raise ValueError("Unknown DATASET_MODE. Use '2class', '3class', or '4class'.")

    ETH_train = sp_utils.CacheDataset(ImageFolder(root=train_dir, transform=s1))
    ETH_test  = sp_utils.CacheDataset(ImageFolder(root=test_dir,  transform=s1))

    return ETH_train, ETH_test, class_names

# ---- build datasets + loaders ----
ETH_train, ETH_test, class_names = build_eth_datasets(DATASET_MODE, use_noisy_test=USE_NOISY_TEST)
class_names = ETH_train.dataset.classes

# If memory permits, one-batch loaders. Otherwise set batch_size=256.
ETH_loader     = DataLoader(ETH_train, batch_size=len(ETH_train), shuffle=False)
ETH_testLoader = DataLoader(ETH_test,  batch_size=len(ETH_test),  shuffle=False)

print("Classes:", ETH_train.dataset.classes)
print("Class->idx:", ETH_train.dataset.class_to_idx)
print("class_names (for confusion matrix etc.):", class_names)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# Now, Show me what you got ...

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:42:39.921123Z","iopub.execute_input":"2026-07-11T15:42:39.921383Z","iopub.status.idle":"2026-07-11T15:42:42.322211Z","shell.execute_reply.started":"2026-07-11T15:42:39.921363Z","shell.execute_reply":"2026-07-11T15:42:42.321621Z"}}
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torch.utils.data import Subset
from SpykeTorch import utils as sp_utils


# --------- Helper: unwrap ImageFolder ---------
def unwrap_imagefolder(ds):
    """Unwrap CacheDataset / Subset and return the underlying ImageFolder."""
    from torchvision.datasets import ImageFolder

    if isinstance(ds, ImageFolder):
        return ds
    if isinstance(ds, sp_utils.CacheDataset):
        return unwrap_imagefolder(ds.dataset)
    if isinstance(ds, Subset):
        return unwrap_imagefolder(ds.dataset)
    raise TypeError(f"Unsupported dataset type: {type(ds)}")


# --------- Show N images per class with file names (with custom order) ---------
def show_samples_with_filenames(
    dataset_like,
    title,
    n_per_class=3,
    max_filename_chars=28,
    class_order=None,            # <--- NEW: desired class order (list of names)
):
    """
    dataset_like: ImageFolder OR CacheDataset OR Subset
    Shows n_per_class images for each class with file names.
    class_order: list of class names in desired order, e.g. ["pear", "cup", "cow", "car"]
    """
    imagefolder = unwrap_imagefolder(dataset_like)
    all_classes = imagefolder.classes            # e.g. ['car', 'cow', 'cup', 'pear']
    class_to_idx = imagefolder.class_to_idx      # e.g. {'car':0,'cow':1,'cup':2,'pear':3}
    samples = imagefolder.samples                # list of (path, label_idx)

    # If no custom order is given, use the ImageFolder order
    if class_order is None:
        class_order = all_classes
    else:
        # sanity check
        if set(class_order) != set(all_classes):
            raise ValueError(
                f"class_order must contain exactly these classes (any order): {all_classes}"
            )

    # Label indices in the desired order
    ordered_label_indices = [class_to_idx[c] for c in class_order]

    # --- select first n_per_class per class, in the desired order ---
    selected = []
    for lbl in ordered_label_indices:
        count = 0
        for path, lbl_sample in samples:
            if lbl_sample == lbl:
                selected.append((path, lbl_sample))
                count += 1
                if count >= n_per_class:
                    break

    rows = len(class_order)
    cols = n_per_class
    plt.figure(figsize=(3.5 * cols, 3.7 * rows))

    idx = 1
    for path, lbl in selected:
        img = Image.open(path).convert("RGB")

        # extract filename only (without full directory)
        filename = path.split("/")[-1]
        if len(filename) > max_filename_chars:
            filename = filename[:max_filename_chars] + "..."

        # class name from original mapping (string is the same either way)
        class_name = all_classes[lbl]

        plt.subplot(rows, cols, idx)
        plt.imshow(img)
        plt.title(f"{class_name} | {filename}", fontsize=9)
        plt.axis("off")
        idx += 1

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()
    
show_samples_with_filenames(
    ETH_train,
    "Train Samples (with file names)",
    n_per_class=3,
    class_order=class_names,
)

show_samples_with_filenames(
    ETH_test,
    "Test Samples (with file names)",
    n_per_class=3,
    class_order=class_names,
)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Select the percentage and Count train/test samples

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:42:42.323404Z","iopub.execute_input":"2026-07-11T15:42:42.323708Z","iopub.status.idle":"2026-07-11T15:42:42.337796Z","shell.execute_reply.started":"2026-07-11T15:42:42.323689Z","shell.execute_reply":"2026-07-11T15:42:42.337140Z"}}
# ===============================================
# BALANCED SUBSET (IN-PLACE) + SAMPLE COUNTS
# ===============================================

from torch.utils.data import DataLoader
from collections import Counter
import numpy as np

# --------- In-place balanced subset (NO SHUFFLE, NO EXTRA CACHE) ---------
def make_balanced_inplace(dataset, percent=20, min_per_class=1):
    """
    Modify the underlying ImageFolder of `dataset` IN-PLACE so that it only
    contains a balanced subset (percent% per class), without shuffling
    and without iterating over dataset[i] (which would cache images).
    """
    assert 0 < percent <= 100, "percent must be in (0, 100]"

    # Get underlying ImageFolder (from CacheDataset / Subset / etc.)
    imagefolder = unwrap_imagefolder(dataset)  # already defined earlier

    # samples = list of (path, label_idx)
    samples = imagefolder.samples
    labels = np.array([lbl for _, lbl in samples])

    # group indices by label (using sample index, not loading images)
    indices_per_class = {}
    for idx, lbl in enumerate(labels):
        indices_per_class.setdefault(lbl, []).append(idx)

    # select per-class subset: FIRST n_keep indices per class (no randomness)
    keep_indices = []
    for lbl, idxs in indices_per_class.items():
        n_total = len(idxs)
        n_keep = max(min_per_class, int(np.floor(n_total * percent / 100.0)))
        chosen = idxs[:n_keep]
        keep_indices.extend(chosen)

    # maintain global order
    keep_indices = sorted(keep_indices)

    # build new samples list
    subset_samples = [samples[i] for i in keep_indices]

    # update ImageFolder in-place
    imagefolder.samples = subset_samples
    # for older/newer torchvision aliases:
    if hasattr(imagefolder, "imgs"):
        imagefolder.imgs = subset_samples
    if hasattr(imagefolder, "targets"):
        imagefolder.targets = [s[1] for s in subset_samples]

    # print per-class subset counts (from samples, no image loading)
    class_map = imagefolder.class_to_idx
    idx_to_class = {v: k for k, v in class_map.items()}

    subset_labels = [lbl for _, lbl in subset_samples]
    subset_counts = Counter(subset_labels)

    print(f"\n=== TRAIN SUBSET ({percent}% per class, in-place, no shuffle) ===")
    for idx, count in subset_counts.items():
        print(f"{idx_to_class[idx]}: {count}")
    print("Total train subset size:", len(subset_samples))

    # nothing to return; ETH_train is modified in-place


# --------- Label extractor (no image loading) ---------
def get_labels(dataset):
    imagefolder = unwrap_imagefolder(dataset)
    labels = [lbl for _, lbl in imagefolder.samples]
    class_map = imagefolder.class_to_idx
    return labels, class_map


# =================================================
# APPLY SUBSET OR FULL TRAIN SET
# =================================================

PERCENT = 100

if PERCENT < 100:
    make_balanced_inplace(ETH_train, percent=PERCENT)  # modifies ETH_train in-place
    ETH_train_used = ETH_train
else:
    ETH_train_used = ETH_train
    # print full train counts
    labels, class_map = get_labels(ETH_train_used)
    counts = Counter(labels)
    idx_to_class = {v: k for k, v in class_map.items()}
    print("\n=== TRAIN SET (full) ===")
    for idx, count in counts.items():
        print(f"{idx_to_class[idx]}: {count}")
    print("Total train size:", len(ETH_train_used))

# DataLoader for TRAIN set (still uses ETH_train_used, but it's just ETH_train)
ETH_loader = DataLoader(
    ETH_train_used,
    batch_size=len(ETH_train_used),
    shuffle=False
)

# =================================================
# TEST SET (always full)
# =================================================

test_labels, class_map_test = get_labels(ETH_test)
test_counts = Counter(test_labels)
idx_to_class_test = {v: k for k, v in class_map_test.items()}

print("\n=== TEST SET (full) ===")
for idx, count in test_counts.items():
    print(f"{idx_to_class_test[idx]}: {count}")
print("Total test size:", len(ETH_test))

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:42:42.338810Z","iopub.execute_input":"2026-07-11T15:42:42.339481Z","iopub.status.idle":"2026-07-11T15:42:44.068502Z","shell.execute_reply.started":"2026-07-11T15:42:42.339451Z","shell.execute_reply":"2026-07-11T15:42:44.067848Z"}}
# # ===============================================
# # SHOW TRAINING IMAGE ORDER (LABELS IN ORDER)
# # ===============================================

# def show_training_order_from_samples(dataset, max_rows=50):
#     imagefolder = unwrap_imagefolder(dataset)
#     samples = imagefolder.samples
#     class_map = imagefolder.class_to_idx
#     idx_to_class = {v: k for k, v in class_map.items()}

#     print("\n=== Training Image Order (first", max_rows, "samples) ===")
#     print("Index | Label | Class Name")
#     print("----------------------------")

#     for i, (_, lbl) in enumerate(samples[:max_rows]):
#         print(f"{i:4d} | {lbl}     | {idx_to_class[lbl]}")

#     # counts
#     labels = [lbl for _, lbl in samples]
#     counts = Counter(labels)
#     print("\n=== Count per class (current ETH_train) ===")
#     for lbl, cnt in counts.items():
#         print(f"{idx_to_class[lbl]}: {cnt}")

# # call it
# show_training_order_from_samples(ETH_train)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Apply DoG and show timesteps

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:42:44.069499Z","iopub.execute_input":"2026-07-11T15:42:44.070179Z","iopub.status.idle":"2026-07-11T15:43:19.392637Z","shell.execute_reply.started":"2026-07-11T15:42:44.070150Z","shell.execute_reply":"2026-07-11T15:43:19.392021Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:43:19.394696Z","iopub.execute_input":"2026-07-11T15:43:19.395038Z","iopub.status.idle":"2026-07-11T15:43:19.399303Z","shell.execute_reply.started":"2026-07-11T15:43:19.395018Z","shell.execute_reply":"2026-07-11T15:43:19.398659Z"}}
# # ============================================================
# # 🔥 RESET TRAINING: delete checkpoints + logs + reinit model
# # ============================================================
# import os
# import glob
# import torch

# print("=== RESETTING TRAINING STATE ===")

# # ---- remove saved checkpoints ----
# for f in ["saved_l1.net", "saved_l2.net", "saved_l3.net"]:
#     if os.path.exists(f):
#         os.remove(f)
#         print("Removed:", f)
#     else:
#         print("Not found (ok):", f)

# # ---- remove convergence log CSVs ----
# if os.path.isdir("convergence"):
#     csvs = glob.glob("convergence/*.csv")
#     if not csvs:
#         print("No CSV logs in 'convergence' (ok).")
#     for c in csvs:
#         os.remove(c)
#         print("Removed log:", c)
# else:
#     print("No 'convergence' folder found (ok).")

# # ---- reinitialize the model ----
# try:
#     visionmodule = visionmoduleETHSELECTED()
#     if torch.cuda.is_available():
#         visionmodule.cuda()
#     print("Model reinitialized: visionmoduleETHSELECTED()")
# except NameError as e:
#     print("⚠️ visionmoduleETHSELECTED is not defined.")
#     print("Make sure the class definition cell has been run above.")
#     raise e

# print("=== RESET COMPLETE ===")

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T15:43:19.400007Z","iopub.execute_input":"2026-07-11T15:43:19.400292Z","iopub.status.idle":"2026-07-11T15:43:19.978438Z","shell.execute_reply.started":"2026-07-11T15:43:19.400257Z","shell.execute_reply":"2026-07-11T15:43:19.977855Z"}}
visionmodule = visionmoduleETHSELECTED()
if use_cuda:
    visionmodule.cuda()

# %% [code] {"execution":{"iopub.status.busy":"2026-07-11T15:43:19.979443Z","iopub.execute_input":"2026-07-11T15:43:19.979699Z","iopub.status.idle":"2026-07-11T15:43:21.637224Z","shell.execute_reply.started":"2026-07-11T15:43:19.979676Z","shell.execute_reply":"2026-07-11T15:43:21.636605Z"},"jupyter":{"outputs_hidden":false}}
# === Convergence logging + plotting ===
import os, time, datetime, csv
import numpy as np
import torch
import matplotlib.pyplot as plt

# ---------------- helpers ----------------
def _fmt_td(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600); m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _layer_module(model, layer_idx: int):
    return getattr(model, f"conv{layer_idx}")

# C_l = mean[w*(1-w)]
def _convergence_C(layer: torch.nn.Module) -> float:
    with torch.no_grad():
        W = layer.weight.detach()
        return float((W * (1.0 - W)).mean().item())

# ---------------- training with CSV logging ----------------
def train_layer(model, loader, layer_idx: int, total_epochs: int, save_path: str,
                save_every: int = 10, stop_C: float = 0.01, log_dir: str = "convergence"):
    """
    STDP train a given layer; after each epoch:
      - compute C_l
      - append to CSV: convergence/conv{layer}_convergence.csv
      - print ETA/progress
    Early-stops when C_l < stop_C.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"conv{layer_idx}_convergence.csv")
    write_header = not os.path.exists(log_file)

    print(f"\n=== Training Layer {layer_idx} | epochs={total_epochs} | save_every={save_every} → {save_path} ===")
    print("Start time:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    start_ts = time.time()

    # iterations per epoch (x-axis in the paper)
    iters_per_epoch = len(loader) if hasattr(loader, "__len__") else sum(1 for _ in loader)

    epoch_times = []
    with open(log_file, "a", newline="") as f:
        wr = csv.writer(f)
        if write_header:
            wr.writerow(["global_iter", "epoch", "C"])
        for epoch in range(1, total_epochs + 1):
            ep_start = time.time()
            # --- one pass over the loader ---
            for it, (data, _) in enumerate(loader):
                train_unsupervise(model, data, layer_idx)
            # --- epoch end: timing + C_l ---
            ep_dur = time.time() - ep_start
            epoch_times.append(ep_dur)
            elapsed = time.time() - start_ts
            mean_ep = sum(epoch_times) / len(epoch_times)
            eta_secs = (total_epochs - epoch) * mean_ep

            C = _convergence_C(_layer_module(model, layer_idx))
            giter = epoch * iters_per_epoch
            print(f"Epoch {epoch:3d} | it≈{giter:6d} | C_{layer_idx}={C:.6f} | "
                  f"Epoch: {_fmt_td(ep_dur)} | Elapsed: {_fmt_td(elapsed)} | ETA: {_fmt_td(eta_secs)}")

            wr.writerow([giter, epoch, f"{C:.8f}"])
            f.flush()

            if (epoch % save_every == 0) or (epoch == total_epochs):
                torch.save(model.state_dict(), save_path)
                print(f"Checkpoint saved → {save_path}")

            if C < stop_C:
                print(f"Layer {layer_idx} converged (C<{stop_C}). Stopping.")
                torch.save(model.state_dict(), save_path)
                break

    print("Finished:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
          "| Total:", _fmt_td(time.time() - start_ts))
    print(f"Final checkpoint → {save_path} | Log → {log_file}")

# ---------------- run training (creates CSVs) ----------------
print("Training the first layer")
if os.path.isfile("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l1.net"):
    visionmodule.load_state_dict(torch.load("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l1.net"))
    print("Loaded existing checkpoint: saved_l1.net (skipping training).")
else:
    train_layer(visionmodule, ETH_loader, layer_idx=1,
                total_epochs=100, save_path="saved_l1.net",
                save_every=10, stop_C=0.001, log_dir="convergence")

print("\nTraining the second layer")
if os.path.isfile("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l2.net"):
    visionmodule.load_state_dict(torch.load("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l2.net"))
    print("Loaded existing checkpoint: saved_l2.net (skipping training).")
else:
    train_layer(visionmodule, ETH_loader, layer_idx=2,
                total_epochs=500, save_path="saved_l2.net",
                save_every=10, stop_C=0.001, log_dir="convergence")

print("\nTraining the third layer")
if os.path.isfile("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l3.net"):
    visionmodule.load_state_dict(torch.load("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l3.net"))
    print("Loaded existing checkpoint: saved_l3.net (skipping training).")
else:
    train_layer(visionmodule, ETH_loader, layer_idx=3,
                total_epochs=1000, save_path="saved_l3.net",
                save_every=10, stop_C=0.001, log_dir="convergence")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Save Weights

# %% [code] {"execution":{"iopub.status.busy":"2026-07-11T15:43:21.638022Z","iopub.execute_input":"2026-07-11T15:43:21.638324Z","iopub.status.idle":"2026-07-11T15:45:46.359150Z","shell.execute_reply.started":"2026-07-11T15:43:21.638283Z","shell.execute_reply":"2026-07-11T15:45:46.358264Z"},"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-10T19:18:18.167471Z","iopub.execute_input":"2026-07-10T19:18:18.167867Z","iopub.status.idle":"2026-07-10T19:18:18.942893Z","shell.execute_reply.started":"2026-07-10T19:18:18.167836Z","shell.execute_reply":"2026-07-10T19:18:18.942118Z"}}
# ---------------- plotting utilities ----------------
def _load_conv_csv(path):
    xs, ys = [], []
    if not os.path.exists(path): 
        return np.array(xs), np.array(ys)
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            xs.append(float(row["global_iter"]))
            ys.append(float(row["C"] ))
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

def plot_convergence_all(log_dir="convergence", smooth=9, mark_last=True, save_path=None):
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
plot_convergence_all(log_dir="convergence", smooth=9, mark_last=True, save_path="convergence_summary.png")

# old individual ones (optional, you can comment them out)
# plot_weight_hist(visionmodule.conv1, title="Conv1 weights")
# plot_weight_hist(visionmodule.conv2, title="Conv2 weights")
# plot_weight_hist(visionmodule.conv3, title="Conv3 weights")

# NEW combined subplot
plot_all_conv_weight_hists(visionmodule, bins=40)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Visualize the kernels

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-10T19:18:18.943656Z","iopub.execute_input":"2026-07-10T19:18:18.944336Z","iopub.status.idle":"2026-07-10T19:18:32.977547Z","shell.execute_reply.started":"2026-07-10T19:18:18.944315Z","shell.execute_reply":"2026-07-10T19:18:32.976575Z"}}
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

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"},"jupyter":{"outputs_hidden":false}}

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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ----------------------------------------------------------
#   FEATURE EXTRACTION (pooled + unpooled)
# ----------------------------------------------------------

def extract_features(dataset, model, pooled=True, max_items=None, time_reduce="max"):
    model.eval()
    X, y = [], []
    n = len(dataset) if max_items is None else min(len(dataset), max_items)

    with torch.no_grad():
        for i in range(n):
            x_i, y_i = dataset[i]
            x_i = x_i.cuda() if torch.cuda.is_available() else x_i

            if pooled:
                # normal Conv3 → amax(HW) → (T,C3) or (C3,)
                f = model(x_i, 3).squeeze()
                if f.ndim == 2:  # (T,C3)
                    if time_reduce == "max":
                        f = f.max(dim=0).values
                    elif time_reduce == "mean":
                        f = f.mean(dim=0)
                    elif time_reduce == "sum":
                        f = f.sum(dim=0)
                X.append(f.cpu().numpy())
                y.append(y_i)
                continue

            # ---------- UNPOOLED: Conv1 → Conv2 → Conv3, no spatial amax ----------
            x = x_i.float()

            pot1 = model.conv1(x)
            spk1, pot1 = sf.fire(pot1, model.conv1_t, True)
            x2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))

            pot2 = model.conv2(x2)
            spk2, pot2 = sf.fire(pot2, model.conv2_t, True)
            x3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))

            pot3 = model.conv3(x3)  # (T,C3,H3,W3)

            if time_reduce == "max":
                feat3 = pot3.max(dim=0).values   # (C3,H3,W3)
            elif time_reduce == "mean":
                feat3 = pot3.mean(dim=0)
            elif time_reduce == "sum":
                feat3 = pot3.sum(dim=0)

            feat3 = feat3.reshape(-1)  # flatten (C3*H3*W3)
            X.append(feat3.cpu().numpy())
            y.append(y_i)

    X = np.vstack(X)
    y = np.array(y)
    print(("POOLED" if pooled else "UNPOOLED"), "feature shape:", X.shape)
    return X, y


# ----------------------------------------------------------
#   EXTRA: Conv3 explicit path + GLOBAL MAX over (H,W)
# ----------------------------------------------------------

def extract_features_conv3_global(dataset, model, max_items=None, time_reduce="max"):
    """
    Explicit path:
      x -> Conv1 -> fire -> pool -> Conv2 -> fire -> pool -> Conv3
      then:
        - reduce over T with max/mean/sum
        - global max over (H,W)
      result: (C3,) per image
    """
    model.eval()
    X, y = [], []
    n = len(dataset) if max_items is None else min(len(dataset), max_items)

    with torch.no_grad():
        for i in range(n):
            x_i, y_i = dataset[i]
            x_i = x_i.cuda() if torch.cuda.is_available() else x_i
            x = x_i.float()

            # Conv1
            pot1 = model.conv1(x)
            spk1, pot1 = sf.fire(pot1, model.conv1_t, True)  # (T,C1,H1,W1)
            x2 = sf.pad(sf.pooling(spk1, 7, 6), (1, 1, 1, 1))

            # Conv2
            pot2 = model.conv2(x2)
            spk2, pot2 = sf.fire(pot2, model.conv2_t, True)
            x3 = sf.pad(sf.pooling(spk2, 2, 2), (2, 2, 2, 2))

            # Conv3
            pot3 = model.conv3(x3)  # (T,C3,H3,W3)

            # time reduction
            if time_reduce == "max":
                feat_t = pot3.max(dim=0).values
            elif time_reduce == "mean":
                feat_t = pot3.mean(dim=0)
            elif time_reduce == "sum":
                feat_t = pot3.sum(dim=0)
            else:
                raise ValueError("time_reduce must be 'max', 'mean', or 'sum'")

            # global max over space
            feat_c = feat_t.amax(dim=(-2, -1))  # (C3,)

            X.append(feat_c.cpu().numpy())
            y.append(y_i)

    X = np.vstack(X)
    y = np.array(y)
    print("CONV3-GLOBAL feature shape:", X.shape)
    return X, y


# ----------------------------------------------------------
#   EXTRACT FEATURE SETS ON TRAIN DATASET
# ----------------------------------------------------------

train_dataset = ETH_train_used   # subset or full
classes = class_names
colors  = plt.cm.tab10(np.linspace(0, 1, len(classes)))

pooled_feats,   pooled_lbls   = extract_features(train_dataset, visionmodule, pooled=True)
unpooled_feats, unpooled_lbls = extract_features(train_dataset, visionmodule, pooled=False)
conv3g_feats,   conv3g_lbls   = extract_features_conv3_global(train_dataset, visionmodule)

# Normalize each feature matrix
pooled_feats   /= (np.linalg.norm(pooled_feats,   axis=1, keepdims=True) + 1e-8)
unpooled_feats /= (np.linalg.norm(unpooled_feats, axis=1, keepdims=True) + 1e-8)
conv3g_feats   /= (np.linalg.norm(conv3g_feats,   axis=1, keepdims=True) + 1e-8)

# ----------------------------------------------------------
#   PCA(3) FOR EACH SET
# ----------------------------------------------------------

pca_p = PCA(n_components=3).fit(pooled_feats)
emb3_p = pca_p.transform(pooled_feats)
emb2_p = emb3_p[:, :2]

pca_u = PCA(n_components=3).fit(unpooled_feats)
emb3_u = pca_u.transform(unpooled_feats)
emb2_u = emb3_u[:, :2]

pca_g = PCA(n_components=3).fit(conv3g_feats)
emb3_g = pca_g.transform(conv3g_feats)
emb2_g = emb3_g[:, :2]

def pc_bounds(emb3):
    return (
        emb3[:,0].min(), emb3[:,0].max(),
        emb3[:,1].min(), emb3[:,1].max(),
        emb3[:,2].min(), emb3[:,2].max()
    )

p1min,p1max,p2min,p2max,p3min,p3max = pc_bounds(emb3_p)
u1min,u1max,u2min,u2max,u3min,u3max = pc_bounds(emb3_u)
g1min,g1max,g2min,g2max,g3min,g3max = pc_bounds(emb3_g)

# ----------------------------------------------------------
#   3×2 SUBPLOT: POOLED / UNPOOLED / CONV3-GLOBAL
# ----------------------------------------------------------

fig = plt.figure(figsize=(16, 18))

# 1) POOLED – 2D
ax = fig.add_subplot(3, 2, 1)
for ci, cname in enumerate(classes):
    mask = (pooled_lbls == ci)
    ax.scatter(emb2_p[mask,0], emb2_p[mask,1],
               s=18, alpha=0.75, color=colors[ci], label=cname)
ax.set_title("Pooled Conv3 – PCA 2D")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.grid(alpha=0.3)
ax.legend()
ax.set_xlim(p1min, p1max); ax.set_ylim(p2min, p2max)

# 2) POOLED – 3D
ax = fig.add_subplot(3, 2, 2, projection="3d")
for ci, cname in enumerate(classes):
    mask = (pooled_lbls == ci)
    ax.scatter(emb3_p[mask,0], emb3_p[mask,1], emb3_p[mask,2],
               s=18, alpha=0.75, color=colors[ci])
ax.set_title("Pooled Conv3 – PCA 3D")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
ax.set_xlim(p1min, p1max); ax.set_ylim(p2min, p2max); ax.set_zlim(p3min, p3max)

# 3) UNPOOLED – 2D
ax = fig.add_subplot(3, 2, 3)
for ci, cname in enumerate(classes):
    mask = (unpooled_lbls == ci)
    ax.scatter(emb2_u[mask,0], emb2_u[mask,1],
               s=18, alpha=0.75, color=colors[ci])
ax.set_title("Unpooled Conv3 – PCA 2D")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.grid(alpha=0.3)
ax.set_xlim(u1min, u1max); ax.set_ylim(u2min, u2max)

# 4) UNPOOLED – 3D
ax = fig.add_subplot(3, 2, 4, projection="3d")
for ci, cname in enumerate(classes):
    mask = (unpooled_lbls == ci)
    ax.scatter(emb3_u[mask,0], emb3_u[mask,1], emb3_u[mask,2],
               s=18, alpha=0.75, color=colors[ci])
ax.set_title("Unpooled Conv3 – PCA 3D")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
ax.set_xlim(u1min, u1max); ax.set_ylim(u2min, u2max); ax.set_zlim(u3min, u3max)

# 5) Conv3 GLOBAL – 2D
ax = fig.add_subplot(3, 2, 5)
for ci, cname in enumerate(classes):
    mask = (conv3g_lbls == ci)
    ax.scatter(emb2_g[mask,0], emb2_g[mask,1],
               s=18, alpha=0.75, color=colors[ci])
ax.set_title("Conv3 Global Max-Pooled – PCA 2D")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.grid(alpha=0.3)
ax.set_xlim(g1min, g1max); ax.set_ylim(g2min, g2max)

# 6) Conv3 GLOBAL – 3D
ax = fig.add_subplot(3, 2, 6, projection="3d")
for ci, cname in enumerate(classes):
    mask = (conv3g_lbls == ci)
    ax.scatter(emb3_g[mask,0], emb3_g[mask,1], emb3_g[mask,2],
               s=18, alpha=0.75, color=colors[ci])
ax.set_title("Conv3 Global Max-Pooled – PCA 3D")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
ax.set_xlim(g1min, g1max); ax.set_ylim(g2min, g2max); ax.set_zlim(g3min, g3max)

plt.tight_layout()
plt.show()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### SVM

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.decomposition import PCA

# ----------------------------------------------------------
# 1) Extract features for TRAIN (subset/full) and TEST (full)
# ----------------------------------------------------------
train_dataset = ETH_train_used    # subset or full, depending on PERCENT
test_dataset  = ETH_test          # always full test

print(">>> Extracting POOLED features (train/test)")
pooled_Xtr, pooled_ytr = extract_features(train_dataset, visionmodule, pooled=True)
pooled_Xte, pooled_yte = extract_features(test_dataset,  visionmodule, pooled=True)

print("\n>>> Extracting UNPOOLED features (train/test)")
unpooled_Xtr, unpooled_ytr = extract_features(train_dataset, visionmodule, pooled=False)
unpooled_Xte, unpooled_yte = extract_features(test_dataset,  visionmodule, pooled=False)

print("\n>>> Extracting Conv3-GLOBAL features (train/test)")
conv3g_Xtr, conv3g_ytr = extract_features_conv3_global(train_dataset, visionmodule)
conv3g_Xte, conv3g_yte = extract_features_conv3_global(test_dataset,  visionmodule)

print("\nShapes:")
print("  POOLED   train:", pooled_Xtr.shape,   " test:", pooled_Xte.shape)
print("  UNPOOLED train:", unpooled_Xtr.shape, " test:", unpooled_Xte.shape)
print("  CONV3-G  train:", conv3g_Xtr.shape,   " test:", conv3g_Xte.shape)

# ----------------------------------------------------------
# 2) Helpers: safe L2-normalization and optional PCA
# ----------------------------------------------------------
def l2_normalize_safe(X):
    X = X.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + 1e-8)

def maybe_pca(X_tr, X_te, target_dim=None):
    """If target_dim is set and current dim > target_dim, reduce with PCA."""
    if target_dim is None:
        return X_tr, X_te, None

    d = X_tr.shape[1]
    if d <= target_dim:
        return X_tr, X_te, None

    k = min(target_dim, d, X_tr.shape[0] - 1)
    print(f"  → Applying PCA to reduce dim from {d} to {k}")
    pca = PCA(n_components=k, random_state=0)
    X_tr_r = pca.fit_transform(X_tr)
    X_te_r = pca.transform(X_te)
    return X_tr_r, X_te_r, pca

# ----------------------------------------------------------
# 3) Train + evaluate linear SVM on one feature space
# ----------------------------------------------------------
def train_eval_svm(X_tr, y_tr, X_te, y_te, name="SVM", reduce_dim=None):
    # normalize first
    X_tr = l2_normalize_safe(X_tr)
    X_te = l2_normalize_safe(X_te)

    # optional PCA (for huge dims like UNPOOLED)
    X_tr, X_te, pca_obj = maybe_pca(X_tr, X_te, target_dim=reduce_dim)

    # standardize
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_trs = scaler.fit_transform(X_tr)
    X_tes = scaler.transform(X_te)

    n_samples, n_features = X_trs.shape

    clf = LinearSVC(C=1.0, max_iter=5000, dual=False)
    clf.fit(X_trs, y_tr)

    y_pred_tr = clf.predict(X_trs)
    y_pred_te = clf.predict(X_tes)

    acc_tr = accuracy_score(y_tr, y_pred_tr)
    acc_te = accuracy_score(y_te, y_pred_te)

    print(f"\n{name}")
    print(f"  dim used = {n_features}")
    print(f"  train acc = {acc_tr:.3f}")
    print(f"  test  acc = {acc_te:.3f}")

    return y_pred_te, acc_tr, acc_te

# ----------------------------------------------------------
# 4) Train SVMs for each representation
#    - POOLED: 400D  → no PCA
#    - UNPOOLED: 78kD → PCA to 128D
#    - Conv3-GLOBAL: 400D → no PCA
# ----------------------------------------------------------
y_pred_pooled,   acc_tr_p, acc_te_p   = train_eval_svm(
    pooled_Xtr,   pooled_ytr,   pooled_Xte,   pooled_yte,
    name="Linear SVM on POOLED Conv3",
    reduce_dim=None
)

y_pred_unpooled, acc_tr_u, acc_te_u   = train_eval_svm(
    unpooled_Xtr, unpooled_ytr, unpooled_Xte, unpooled_yte,
    name="Linear SVM on UNPOOLED Conv3",
    reduce_dim=128   # shrink from 78,400 → 128
)

y_pred_conv3g,   acc_tr_g, acc_te_g   = train_eval_svm(
    conv3g_Xtr,   conv3g_ytr,   conv3g_Xte,   conv3g_yte,
    name="Linear SVM on Conv3-GLOBAL",
    reduce_dim=None
)

# ----------------------------------------------------------
# 5) Confusion matrices (TEST set) for all three
# ----------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

labels_idx = range(len(classes))  # classes = class_names from earlier

cm_p = confusion_matrix(pooled_yte,   y_pred_pooled,   labels=labels_idx)
cm_u = confusion_matrix(unpooled_yte, y_pred_unpooled, labels=labels_idx)
cm_g = confusion_matrix(conv3g_yte,   y_pred_conv3g,   labels=labels_idx)

disp_p = ConfusionMatrixDisplay(cm_p, display_labels=classes)
disp_u = ConfusionMatrixDisplay(cm_u, display_labels=classes)
disp_g = ConfusionMatrixDisplay(cm_g, display_labels=classes)

disp_p.plot(ax=axes[0], colorbar=False)
axes[0].set_title(f"POOLED Conv3 – Linear SVM\nTest acc = {acc_te_p:.3f}")

disp_u.plot(ax=axes[1], colorbar=False)
axes[1].set_title(f"UNPOOLED Conv3 – Linear SVM\nTest acc = {acc_te_u:.3f}")

disp_g.plot(ax=axes[2], colorbar=False)
axes[2].set_title(f"Conv3 Global Max – Linear SVM\nTest acc = {acc_te_g:.3f}")

for ax in axes:
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.sca(ax)
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}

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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}
# ===================== Classification =====================

# Get train data
for data, target in ETH_loader:
    train_X, train_y = test(visionmodule, data, target, 3)

# Get test data
for data, target in ETH_testLoader:
    test_X, test_y = test(visionmodule, data, target, 3)

# ----------------- SVM classifier -----------------
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix

clf = LinearSVC(C=2.4)
clf.fit(train_X, train_y)

predict_train = clf.predict(train_X)
predict_test  = clf.predict(test_X)

def get_performance(X, y, predictions):
    correct = 0
    silence = 0
    for i in range(len(predictions)):
        if X[i].sum() == 0:
            silence += 1
        else:
            if predictions[i] == y[i]:
                correct += 1
    return (correct/len(X), (len(X) - (correct + silence)) / len(X), silence/len(X))

print("SVM train performance:", get_performance(train_X, train_y, predict_train))
print("SVM test  performance:", get_performance(test_X, test_y,  predict_test))

# ----------------- Confusion matrix (4 classes) -----------------
# Make sure this order matches ETH_train.dataset.classes
# Keep display order aligned with ImageFolder label indices.
class_names = unwrap_imagefolder(ETH_train_used).classes

cm = confusion_matrix(test_y, predict_test)
print("\nConfusion matrix:")
header = "           " + "   ".join([f"Pred: {c:6}" for c in class_names])
print(header)

for i, row in enumerate(cm):
    row_str = "   ".join([f"{val:10d}" for val in row])
    print(f"True {class_names[i]:6}  {row_str}")

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.260Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-07-10T17:28:19.261Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
!pip install brian2 brian2cuda

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Collect Neural Activities

# %% [code] {"jupyter":{"outputs_hidden":false}}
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
        x_i = x_i.to(device).float()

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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T17:55:46.469981Z","iopub.execute_input":"2026-07-11T17:55:46.470766Z","iopub.status.idle":"2026-07-11T17:55:51.387441Z","shell.execute_reply.started":"2026-07-11T17:55:46.470737Z","shell.execute_reply":"2026-07-11T17:55:51.386444Z"}}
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

# %% [markdown]
# ## Decision Dynamics Videos
# 
# MP4 files are saved under `decision_dynamics_videos/`.
# MP4 is much more memory-friendly than GIF in Kaggle notebooks.
# 

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T18:12:17.221950Z","iopub.execute_input":"2026-07-11T18:12:17.222878Z","iopub.status.idle":"2026-07-11T18:14:01.792074Z","shell.execute_reply.started":"2026-07-11T18:12:17.222850Z","shell.execute_reply":"2026-07-11T18:14:01.791429Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T18:16:26.441070Z","iopub.execute_input":"2026-07-11T18:16:26.442042Z","iopub.status.idle":"2026-07-11T18:16:26.640759Z","shell.execute_reply.started":"2026-07-11T18:16:26.442013Z","shell.execute_reply":"2026-07-11T18:16:26.639814Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T18:16:39.909402Z","iopub.execute_input":"2026-07-11T18:16:39.910080Z","iopub.status.idle":"2026-07-11T18:18:36.148920Z","shell.execute_reply.started":"2026-07-11T18:16:39.910053Z","shell.execute_reply":"2026-07-11T18:18:36.148012Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":true},"execution":{"iopub.status.busy":"2026-07-11T18:20:32.185348Z","iopub.execute_input":"2026-07-11T18:20:32.186056Z","iopub.status.idle":"2026-07-11T18:20:46.131033Z","shell.execute_reply.started":"2026-07-11T18:20:32.186027Z","shell.execute_reply":"2026-07-11T18:20:46.129621Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-07-11T18:20:58.336276Z","iopub.execute_input":"2026-07-11T18:20:58.336548Z","iopub.status.idle":"2026-07-11T18:22:09.823932Z","shell.execute_reply.started":"2026-07-11T18:20:58.336531Z","shell.execute_reply":"2026-07-11T18:22:09.823086Z"}}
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