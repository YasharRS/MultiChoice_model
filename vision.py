# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Vision Module

# %% [code]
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ================== Select dataset ==================
from torchvision.datasets import ImageFolder
from SpykeTorch import utils as sp_utils
from torch.utils.data import DataLoader

# ---- CONFIG: choose which experiment you are running ----
DATASET_MODE   = "4class"   # "2class", "3class", or "4class"
USE_NOISY_TEST = True      # only relevant for the 3-class experiment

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
        train_dir = "/kaggle/input/datasets/yasharrs/eth-animal/4-class_trainnoisy/4-class_train+noisy"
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

# %% [code]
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

PERCENT = 25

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

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ===============================================
# SHOW TRAINING IMAGE ORDER (LABELS IN ORDER)
# ===============================================

def show_training_order_from_samples(dataset, max_rows=50):
    imagefolder = unwrap_imagefolder(dataset)
    samples = imagefolder.samples
    class_map = imagefolder.class_to_idx
    idx_to_class = {v: k for k, v in class_map.items()}

    print("\n=== Training Image Order (first", max_rows, "samples) ===")
    print("Index | Label | Class Name")
    print("----------------------------")

    for i, (_, lbl) in enumerate(samples[:max_rows]):
        print(f"{i:4d} | {lbl}     | {idx_to_class[lbl]}")

    # counts
    labels = [lbl for _, lbl in samples]
    counts = Counter(labels)
    print("\n=== Count per class (current ETH_train) ===")
    for lbl, cnt in counts.items():
        print(f"{idx_to_class[lbl]}: {cnt}")

# call it
show_training_order_from_samples(ETH_train)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Apply DoG and show timesteps

# %% [code]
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
visionmodule = visionmoduleETHSELECTED()
if use_cuda:
    visionmodule.cuda()

# %% [code]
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
if os.path.isfile("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l1.net-"):
    visionmodule.load_state_dict(torch.load("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l1.net"))
    print("Loaded existing checkpoint: saved_l1.net (skipping training).")
else:
    train_layer(visionmodule, ETH_loader, layer_idx=1,
                total_epochs=100, save_path="saved_l1.net",
                save_every=10, stop_C=0.001, log_dir="convergence")

print("\nTraining the second layer")
if os.path.isfile("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l2.net-"):
    visionmodule.load_state_dict(torch.load("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l2.net"))
    print("Loaded existing checkpoint: saved_l2.net (skipping training).")
else:
    train_layer(visionmodule, ETH_loader, layer_idx=2,
                total_epochs=500, save_path="saved_l2.net",
                save_every=10, stop_C=0.001, log_dir="convergence")

print("\nTraining the third layer")
if os.path.isfile("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l3.net-"):
    visionmodule.load_state_dict(torch.load("/kaggle/input/datasets/yasharrs/multi-choice/W_4-class_V1/saved_l3.net"))
    print("Loaded existing checkpoint: saved_l3.net (skipping training).")
else:
    train_layer(visionmodule, ETH_loader, layer_idx=3,
                total_epochs=1000, save_path="saved_l3.net",
                save_every=10, stop_C=0.001, log_dir="convergence")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Save Conv3 Activity Cache for Decision Notebook

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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
    for lbl, idx in {}.items():  # old compact grid disabled; see dashboard below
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

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Intermediate Response Dashboard

# %% [code] {"jupyter":{"outputs_hidden":false}}
# This replaces the old compact 3x4 grid with a more readable diagnostic.
# It shows spatial activity, spike timing, dominant channels, and layer statistics.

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
# TODO: add reset to train again

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Classification

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ### Feature Space

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code]

# ----------------------------------------------------------
# 6) Noise-level performance plots for noisy test filenames
#    Expected filename pattern: car1-066-027-0.68.jpg
# ----------------------------------------------------------
import os
import re

def get_noise_levels_from_dataset(dataset_like):
    """
    Parse decimal noise levels from ImageFolder sample filenames.
    Example: car1-066-027-0.68.jpg -> 0.68

    Returns an array with one level per sample. Samples without a decimal
    suffix get np.nan, so clean test sets are handled gracefully.
    """
    imagefolder = unwrap_imagefolder(dataset_like)
    levels = []
    for path, _ in imagefolder.samples:
        stem = os.path.splitext(os.path.basename(path))[0]
        match = re.search(r"-(\d+\.\d+)$", stem)
        levels.append(float(match.group(1)) if match else np.nan)
    return np.array(levels, dtype=float)

def plot_accuracy_by_noise_level(y_true, y_pred, noise_levels, class_names, title):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    noise_levels = np.asarray(noise_levels, dtype=float)

    valid = ~np.isnan(noise_levels)
    if not valid.any():
        print(f"{title}: no decimal noise levels found in filenames; skipping noise plot.")
        return

    levels = np.array(sorted(np.unique(noise_levels[valid])))
    overall_acc = []
    counts = []
    class_acc = {c: [] for c in range(len(class_names))}

    print(f"\n{title} - accuracy by noise level")
    for level in levels:
        mask = valid & np.isclose(noise_levels, level)
        acc = accuracy_score(y_true[mask], y_pred[mask])
        overall_acc.append(acc)
        counts.append(int(mask.sum()))
        print(f"  noise={level:.2f} | n={mask.sum():4d} | acc={acc:.3f}")

        for c in range(len(class_names)):
            cmask = mask & (y_true == c)
            c_acc = accuracy_score(y_true[cmask], y_pred[cmask]) if cmask.any() else np.nan
            class_acc[c].append(c_acc)
            if cmask.any():
                print(f"    {class_names[c]:>10s}: n={cmask.sum():4d} | acc={c_acc:.3f}")
            else:
                print(f"    {class_names[c]:>10s}: n=   0 | acc=nan")

    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(levels, overall_acc, marker="o", linewidth=2)
    axes[0].set_title(title)
    axes[0].set_xlabel("Noise level")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.3)
    for x, y, n in zip(levels, overall_acc, counts):
        axes[0].annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8)

    for c, cname in enumerate(class_names):
        axes[1].plot(levels, class_acc[c], marker="o", linewidth=2, label=cname)
    axes[1].set_title(f"{title} by class")
    axes[1].set_xlabel("Noise level")
    axes[1].set_ylabel("Class accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.show()

noise_levels = get_noise_levels_from_dataset(test_dataset)
plot_accuracy_by_noise_level(pooled_yte, y_pred_pooled, noise_levels, classes,
                             "Linear SVM on POOLED Conv3")
plot_accuracy_by_noise_level(unpooled_yte, y_pred_unpooled, noise_levels, classes,
                             "Linear SVM on UNPOOLED Conv3")
plot_accuracy_by_noise_level(conv3g_yte, y_pred_conv3g, noise_levels, classes,
                             "Linear SVM on Conv3-GLOBAL")


# %% [code]
# ----------------------------------------------------------
# 7) Clean-to-noisy Conv3 feature drift plots
#    Pairs clean images with noisy variants:
#      clean: car1-066-027.png
#      noisy: car1-066-027-0.68.jpg
# ----------------------------------------------------------
from torchvision.datasets import ImageFolder
from sklearn.manifold import TSNE

def _dataset_root(dataset_like):
    return unwrap_imagefolder(dataset_like).root

def _paired_test_roots(dataset_like):
    """
    Infer clean/noisy sibling test folders from the active test dataset.
    Works when root is either .../test or .../test_noisy.
    """
    root = _dataset_root(dataset_like)
    parent = os.path.dirname(root)
    name = os.path.basename(root)
    if name == "test_noisy":
        clean_root = os.path.join(parent, "test")
        noisy_root = root
    elif name == "test":
        clean_root = root
        noisy_root = os.path.join(parent, "test_noisy")
    else:
        raise ValueError(f"Expected test root to end with 'test' or 'test_noisy', got: {root}")
    if not os.path.isdir(clean_root):
        raise FileNotFoundError(f"Clean test folder not found: {clean_root}")
    if not os.path.isdir(noisy_root):
        raise FileNotFoundError(f"Noisy test folder not found: {noisy_root}")
    return clean_root, noisy_root

def _clean_key_from_path(path):
    return os.path.splitext(os.path.basename(path))[0]

def _noisy_key_and_level_from_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    match = re.search(r"-(\d+\.\d+)$", stem)
    if match is None:
        return None, np.nan
    return stem[:match.start()], float(match.group(1))

def _sample_metadata(dataset_like, noisy=False):
    imagefolder = unwrap_imagefolder(dataset_like)
    rows = []
    for i, (path, label) in enumerate(imagefolder.samples):
        if noisy:
            key, level = _noisy_key_and_level_from_path(path)
        else:
            key, level = _clean_key_from_path(path), np.nan
        rows.append({
            "index": i,
            "path": path,
            "key": key,
            "label": label,
            "noise": level,
            "class_name": imagefolder.classes[label],
        })
    return rows

def build_clean_noisy_pair_datasets(reference_test_dataset):
    clean_root, noisy_root = _paired_test_roots(reference_test_dataset)
    clean_ds = sp_utils.CacheDataset(ImageFolder(root=clean_root, transform=s1))
    noisy_ds = sp_utils.CacheDataset(ImageFolder(root=noisy_root, transform=s1))

    clean_if = unwrap_imagefolder(clean_ds)
    noisy_if = unwrap_imagefolder(noisy_ds)
    if clean_if.classes != noisy_if.classes:
        raise ValueError(f"Class order mismatch: clean={clean_if.classes}, noisy={noisy_if.classes}")
    return clean_ds, noisy_ds

def paired_conv3_global_feature_drift(model, reference_test_dataset, max_pairs_per_class=None):
    clean_ds, noisy_ds = build_clean_noisy_pair_datasets(reference_test_dataset)
    clean_meta_all = _sample_metadata(clean_ds, noisy=False)
    noisy_meta_all = _sample_metadata(noisy_ds, noisy=True)

    clean_by_key = {m["key"]: m for m in clean_meta_all}
    noisy_meta = [m for m in noisy_meta_all if m["key"] in clean_by_key]

    if max_pairs_per_class is not None:
        kept_clean_counts = {}
        allowed_keys = set()
        for m in clean_meta_all:
            c = m["label"]
            kept_clean_counts.setdefault(c, 0)
            if kept_clean_counts[c] < max_pairs_per_class:
                allowed_keys.add(m["key"])
                kept_clean_counts[c] += 1
        noisy_meta = [m for m in noisy_meta if m["key"] in allowed_keys]

    clean_keys = sorted({m["key"] for m in noisy_meta})
    clean_meta = [clean_by_key[k] for k in clean_keys]

    clean_indices = [m["index"] for m in clean_meta]
    noisy_indices = [m["index"] for m in noisy_meta]

    clean_subset = torch.utils.data.Subset(clean_ds, clean_indices)
    noisy_subset = torch.utils.data.Subset(noisy_ds, noisy_indices)

    print(f"\nExtracting clean/noisy paired Conv3-GLOBAL features")
    print(f"  clean roots: {_dataset_root(clean_ds)}")
    print(f"  noisy roots: {_dataset_root(noisy_ds)}")
    print(f"  clean images paired: {len(clean_subset)}")
    print(f"  noisy variants paired: {len(noisy_subset)}")

    X_clean, y_clean = extract_features_conv3_global(clean_subset, model)
    X_noisy, y_noisy = extract_features_conv3_global(noisy_subset, model)

    clean_lookup = {m["key"]: i for i, m in enumerate(clean_meta)}
    noisy_to_clean = np.array([clean_lookup[m["key"]] for m in noisy_meta])
    noise_levels_pair = np.array([m["noise"] for m in noisy_meta], dtype=float)

    return {
        "X_clean": l2_normalize_safe(X_clean),
        "y_clean": y_clean,
        "clean_meta": clean_meta,
        "X_noisy": l2_normalize_safe(X_noisy),
        "y_noisy": y_noisy,
        "noisy_meta": noisy_meta,
        "noisy_to_clean": noisy_to_clean,
        "noise_levels": noise_levels_pair,
        "class_names": unwrap_imagefolder(clean_ds).classes,
    }

def _project_features_for_drift(X_clean, X_noisy, method="pca", random_state=0):
    X = np.vstack([X_clean, X_noisy])
    if method == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
        emb = reducer.fit_transform(X)
    elif method == "tsne":
        start = PCA(n_components=min(50, X.shape[1], X.shape[0] - 1), random_state=random_state).fit_transform(X)
        perplexity = min(30, max(5, (X.shape[0] - 1) // 3))
        reducer = TSNE(n_components=2, perplexity=perplexity, init="pca",
                       learning_rate="auto", random_state=random_state)
        emb = reducer.fit_transform(start)
    elif method == "umap":
        try:
            import umap
        except ImportError:
            print("UMAP is not installed; skipping UMAP plot. Install with: pip install umap-learn")
            return None, None
        reducer = umap.UMAP(n_components=2, random_state=random_state)
        emb = reducer.fit_transform(X)
    else:
        raise ValueError("method must be 'pca', 'tsne', or 'umap'")

    n_clean = len(X_clean)
    return emb[:n_clean], emb[n_clean:]

def plot_clean_to_noisy_feature_drift(pair_data, method="pca", max_arrows=250, random_state=0):
    clean_emb, noisy_emb = _project_features_for_drift(
        pair_data["X_clean"], pair_data["X_noisy"], method=method, random_state=random_state
    )
    if clean_emb is None:
        return

    y_clean = pair_data["y_clean"]
    y_noisy = pair_data["y_noisy"]
    noisy_to_clean = pair_data["noisy_to_clean"]
    noise_levels_pair = pair_data["noise_levels"]
    class_names = pair_data["class_names"]

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    fig, ax = plt.subplots(figsize=(9, 7))

    # Clean class clusters.
    for c, cname in enumerate(class_names):
        mask = y_clean == c
        ax.scatter(clean_emb[mask, 0], clean_emb[mask, 1],
                   s=55, color=colors[c], marker="o", edgecolors="black",
                   linewidths=0.5, label=f"clean {cname}")
        if mask.any():
            center = clean_emb[mask].mean(axis=0)
            ax.text(center[0], center[1], cname, fontsize=11, weight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.5", alpha=0.75))

    # Noisy variants, colored by true class and faded by noise level.
    for c in range(len(class_names)):
        mask = y_noisy == c
        ax.scatter(noisy_emb[mask, 0], noisy_emb[mask, 1],
                   s=22, color=colors[c], marker="x", alpha=0.55)

    rng = np.random.default_rng(random_state)
    arrow_indices = np.arange(len(noisy_emb))
    if len(arrow_indices) > max_arrows:
        arrow_indices = rng.choice(arrow_indices, size=max_arrows, replace=False)

    levels = sorted(np.unique(noise_levels_pair[~np.isnan(noise_levels_pair)]))
    max_level = max(levels) if levels else 1.0
    min_level = min(levels) if levels else 0.0
    denom = max(max_level - min_level, 1e-8)

    for i in arrow_indices:
        src = clean_emb[noisy_to_clean[i]]
        dst = noisy_emb[i]
        level_alpha = 0.15 + 0.45 * ((noise_levels_pair[i] - min_level) / denom)
        ax.annotate(
            "",
            xy=dst,
            xytext=src,
            arrowprops=dict(arrowstyle="->", color=colors[y_noisy[i]], alpha=level_alpha, lw=0.8),
        )

    ax.set_title(f"Conv3-GLOBAL clean-to-noisy feature drift ({method.upper()})")
    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.show()

def plot_noise_centroid_drift(pair_data, method="pca", random_state=0):
    clean_emb, noisy_emb = _project_features_for_drift(
        pair_data["X_clean"], pair_data["X_noisy"], method=method, random_state=random_state
    )
    if clean_emb is None:
        return

    y_clean = pair_data["y_clean"]
    y_noisy = pair_data["y_noisy"]
    noise_levels_pair = pair_data["noise_levels"]
    class_names = pair_data["class_names"]
    levels = np.array(sorted(np.unique(noise_levels_pair[~np.isnan(noise_levels_pair)])))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    fig, ax = plt.subplots(figsize=(9, 7))
    for c, cname in enumerate(class_names):
        clean_center = clean_emb[y_clean == c].mean(axis=0)
        ax.scatter(clean_center[0], clean_center[1], s=120, color=colors[c],
                   edgecolors="black", marker="o", label=f"{cname} clean")
        last = clean_center
        for level in levels:
            mask = (y_noisy == c) & np.isclose(noise_levels_pair, level)
            if not mask.any():
                continue
            center = noisy_emb[mask].mean(axis=0)
            ax.plot([last[0], center[0]], [last[1], center[1]], color=colors[c], linewidth=2, alpha=0.8)
            ax.scatter(center[0], center[1], s=70, color=colors[c], marker="x")
            ax.text(center[0], center[1], f"{level:.2f}", fontsize=8)
            last = center

    ax.set_title(f"Class centroid drift across noise levels ({method.upper()})")
    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.show()

pair_data = paired_conv3_global_feature_drift(
    visionmodule,
    test_dataset,
    max_pairs_per_class=None,   # set to e.g. 12 if the arrow plot is too crowded
)

plot_clean_to_noisy_feature_drift(pair_data, method="pca", max_arrows=300)
plot_noise_centroid_drift(pair_data, method="pca")

# t-SNE is slower but often clearer for cluster drift.
plot_clean_to_noisy_feature_drift(pair_data, method="tsne", max_arrows=300)
plot_noise_centroid_drift(pair_data, method="tsne")

# Optional: uncomment if umap-learn is installed.
# plot_clean_to_noisy_feature_drift(pair_data, method="umap", max_arrows=300)
# plot_noise_centroid_drift(pair_data, method="umap")


# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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

# %% [code] {"jupyter":{"outputs_hidden":false}}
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



# %% [code] {"jupyter":{"outputs_hidden":false}}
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
