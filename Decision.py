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

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# TODO: I'm not sure that i'm plotting or not. make sure

# %% [code] {"jupyter":{"source_hidden":true}}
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

# %% [code] {"jupyter":{"source_hidden":true}}
# import numpy as np
# import matplotlib.pyplot as plt
# import os

# # ----------------------------
# # Configure paths
# # ----------------------------
# BASE = "/kaggle/working/"
# STIM_FILES = {
#     "unpooled":  os.path.join(BASE, "stim_all_unpooled.npy"),
#     "pooled":    os.path.join(BASE, "stim_all_pooled.npy"),
#     "maxpooled": os.path.join(BASE, "stim_all_maxpooled.npy"),
# }
# CLASS_NAMES_PATH = os.path.join(BASE, "class_names.npy")
# Y_PATH = os.path.join(BASE, "y_test_labels.npy")
# NAMES_PATH = os.path.join(BASE, "test_image_paths.npy")

# # ----------------------------
# # Trial timing (must match decision script)
# # ----------------------------
# stim_on_ms = 300.0
# stim_off_ms = 800.0
# trial_runtime_ms = 1500.0
# dt_ms = 0.5

# def _build_trial_traces(stim_arr, trial_idx):
#     """
#     Reconstruct per-time-step Poisson rates (Hz) for ONE trial,
#     exactly matching your TimedArray-building logic.
#     stim_arr: (K, N_images, T_levels)
#     returns: traces (K, steps_per_trial)
#     """
#     K, N, T_levels = stim_arr.shape
#     if not (0 <= trial_idx < N):
#         raise ValueError(f"trial_idx must be in [0, {N-1}]")

#     steps_per_trial = int(np.round(trial_runtime_ms / dt_ms))
#     traces = np.zeros((K, steps_per_trial), dtype=float)

#     stim_on_s  = stim_on_ms / 1000.0
#     stim_off_s = stim_off_ms / 1000.0
#     dt_s = dt_ms / 1000.0
#     level_duration_s = (stim_off_s - stim_on_s) / float(T_levels)

#     for j in range(steps_per_trial):
#         t_in_trial = j * dt_s
#         if (t_in_trial >= stim_on_s) and (t_in_trial < stim_off_s):
#             level = int((t_in_trial - stim_on_s) / level_duration_s)
#             level = max(0, min(T_levels - 1, level))
#             traces[:, j] = stim_arr[:, trial_idx, level]  # Hz
#         else:
#             traces[:, j] = 0.0

#     return traces

# def _safe_load_names(path, N):
#     try:
#         arr = np.load(path, allow_pickle=True)
#         if len(arr) == N:
#             return arr
#     except Exception:
#         pass
#     return None

# def dataset_diagnostics(stim_arr, class_names, topk=10):
#     """
#     Global diagnostics: how sparse is each class evidence across the whole dataset?
#     stim_arr: (K,N,T_levels)
#     """
#     K, N, T_levels = stim_arr.shape
#     total_points = N * T_levels

#     nonzero = (stim_arr > 0).sum(axis=(1, 2))
#     meanv   = stim_arr.mean(axis=(1, 2))
#     maxv    = stim_arr.max(axis=(1, 2))

#     order = np.argsort(-nonzero)

#     print("\n" + "="*80)
#     print("GLOBAL DATASET DIAGNOSTICS (over stim_arr levels, not time-steps)")
#     print(f"Shape: K={K}, N={N}, T_levels={T_levels}, total_points=N*T_levels={total_points}")
#     print("-"*80)
#     for k in range(K):
#         pct = 100.0 * nonzero[k] / total_points
#         print(f"{k:>2} {class_names[k]:<10} nonzero={int(nonzero[k]):>6} ({pct:>6.2f}%) "
#               f"mean={meanv[k]:>8.4f}  max={maxv[k]:>8.3f}")
#     print("-"*80)
#     print("Most nonzero classes:", [(int(i), class_names[int(i)], int(nonzero[int(i)])) for i in order[:topk]])
#     print("="*80 + "\n")

# def show_trial_input(
#     trial_idx: int,
#     representation: str = "maxpooled",
#     print_top_points: int = 10,
#     show_global_diagnostics: bool = False,
#     plot_full: bool = True,
#     plot_stim_zoom: bool = True,
#     plot_bar_sums: bool = True
# ):
#     """
#     Show the *actual stimulus input rates* (Hz) per class for a given trial,
#     matching your TimedArray-building logic.

#     Adds:
#       - stimulus-window stats (sum/mean/max/nonzero/%nonzero)
#       - "dominance ratio" winner_sum / runnerup_sum
#       - multiple winner rules (sum/mean/max)
#       - optional global dataset diagnostics for the chosen representation
#       - plots: full trace, zoomed stim window, bar of stim sums
#     """
#     if representation not in STIM_FILES:
#         raise ValueError(f"representation must be one of {list(STIM_FILES.keys())}")

#     stim_arr = np.load(STIM_FILES[representation])  # (K, N, T_levels)
#     class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True).tolist()
#     y = np.load(Y_PATH)

#     K, N, T_levels = stim_arr.shape
#     if not (0 <= trial_idx < N):
#         raise ValueError(f"trial_idx must be in [0, {N-1}]")

#     names = _safe_load_names(NAMES_PATH, N)
#     img_path = str(names[trial_idx]) if names is not None else None

#     if show_global_diagnostics:
#         dataset_diagnostics(stim_arr, class_names)

#     traces = _build_trial_traces(stim_arr, trial_idx)  # (K, steps_per_trial)
#     steps_per_trial = traces.shape[1]
#     t_ms = np.arange(steps_per_trial) * dt_ms

#     # stimulus window mask (time-steps)
#     stim_mask = (t_ms >= stim_on_ms) & (t_ms < stim_off_ms)

#     # stats within window
#     win = traces[:, stim_mask]  # (K, steps_in_window)
#     steps_win = win.shape[1]

#     win_sum = win.sum(axis=1)
#     win_mean = win.mean(axis=1)
#     win_max = win.max(axis=1)
#     win_nonzero = (win > 0).sum(axis=1)
#     win_nonzero_pct = 100.0 * win_nonzero / max(1, steps_win)

#     # who "wins" by different rules
#     best_sum = int(np.argmax(win_sum))
#     best_mean = int(np.argmax(win_mean))
#     best_max = int(np.argmax(win_max))

#     # dominance ratio by sum
#     sorted_sums = np.sort(win_sum)[::-1]
#     dom_ratio = float(sorted_sums[0] / (sorted_sums[1] + 1e-9)) if K >= 2 else np.inf

#     true_lbl = int(y[trial_idx])
#     title = f"Trial {trial_idx} | true={class_names[true_lbl]} ({true_lbl})"
#     if img_path is not None:
#         title += f"\n{img_path}"

#     print("\n" + "=" * 90)
#     print(title)
#     print(f"representation={representation} | stim_arr: (K,N,T_levels)=({K},{N},{T_levels})")
#     print(f"steps_per_trial={steps_per_trial} (dt={dt_ms}ms) | stim window = [{stim_on_ms},{stim_off_ms}) ms "
#           f"= {steps_win} steps")
#     print("-" * 90)

#     # per-class summary table
#     print("Per-class stimulus evidence (within STIM WINDOW):")
#     print(f"{'k':>2} {'class':<12} {'sum':>10} {'mean':>10} {'max':>10} {'nz':>8} {'nz%':>8}")
#     for k in range(K):
#         print(f"{k:>2} {class_names[k]:<12} {win_sum[k]:>10.3f} {win_mean[k]:>10.4f} "
#               f"{win_max[k]:>10.3f} {int(win_nonzero[k]):>8} {win_nonzero_pct[k]:>7.2f}")

#     print("-" * 90)
#     print(f"Winner-by-sum : {best_sum} ({class_names[best_sum]})")
#     print(f"Winner-by-mean: {best_mean} ({class_names[best_mean]})")
#     print(f"Winner-by-max : {best_max} ({class_names[best_max]})")
#     print(f"Dominance ratio (sum winner / sum runner-up): {dom_ratio:.3f}")
#     print("=" * 90)

#     # also show raw level values for this trial (helpful if you suspect mapping bug)
#     level_sums = stim_arr[:, trial_idx, :].sum(axis=1)
#     print("\nRaw stim_arr[:, trial, level] sums (LEVEL DOMAIN, not time-steps):")
#     for k in range(K):
#         print(f"  {k:>2} {class_names[k]:<12} level_sum={level_sums[k]:>10.3f}")
#     print("-" * 90)

#     # show nonzero timepoints samples per class (time_ms -> rate)
#     if print_top_points > 0:
#         print("Example non-zero timepoints per class (time_ms -> rate_Hz):")
#         for k in range(K):
#             idxs = np.where(traces[k] > 0)[0]
#             if len(idxs) == 0:
#                 print(f"  {k:>2} {class_names[k]:<12}: (none)")
#                 continue

#             # compress into plateaus: take the first index of each new value
#             vals = traces[k, idxs]
#             keep = np.ones_like(idxs, dtype=bool)
#             keep[1:] = vals[1:] != vals[:-1]
#             plateau_idxs = idxs[keep]

#             sample = plateau_idxs[:min(len(plateau_idxs), print_top_points)]
#             pairs = [(float(t_ms[ii]), float(traces[k, ii])) for ii in sample]
#             print(f"  {k:>2} {class_names[k]:<12}: {pairs}")
#         print("-" * 90)

#     # ----------------------------
#     # Plots
#     # ----------------------------
#     if plot_full:
#         plt.figure(figsize=(13, 4.5))
#         for k in range(K):
#             plt.plot(t_ms, traces[k], label=f"{k}:{class_names[k]}")
#         plt.axvline(stim_on_ms, linestyle="--")
#         plt.axvline(stim_off_ms, linestyle="--")
#         plt.xlabel("time within trial (ms)")
#         plt.ylabel("stimulus Poisson rate (Hz)")
#         plt.title(title + "\n(full trial)")
#         plt.legend()
#         plt.tight_layout()
#         plt.show()

#     if plot_stim_zoom:
#         plt.figure(figsize=(13, 4.5))
#         for k in range(K):
#             plt.plot(t_ms[stim_mask], win[k], label=f"{k}:{class_names[k]}")
#         plt.xlabel("time within stim window (ms)")
#         plt.ylabel("stimulus Poisson rate (Hz)")
#         plt.title(title + "\n(stimulus window zoom)")
#         plt.legend()
#         plt.tight_layout()
#         plt.show()

#     if plot_bar_sums:
#         plt.figure(figsize=(8, 4))
#         xs = np.arange(K)
#         plt.bar(xs, win_sum)
#         plt.xticks(xs, class_names, rotation=30, ha="right")
#         plt.ylabel("Sum of stimulus rate (Hz) over stim window")
#         plt.title(f"Trial {trial_idx} evidence by class (sum over stim window)")
#         plt.tight_layout()
#         plt.show()


# # ----------------------------
# # Example usage
# # ----------------------------
# show_trial_input(0, "maxpooled", show_global_diagnostics=True)
# show_trial_input(0, "pooled", show_global_diagnostics=True)
# show_trial_input(0, "unpooled", show_global_diagnostics=True)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## Decision Making

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# below one is the classic

# %% [code] {"jupyter":{"source_hidden":true}}
# """
# Brian2/Brian2CUDA-compatible Wang (2002) multi-class decision circuit
# driven by Conv3 evidence (maxpooled/pooled/unpooled).

# FIXED:
# - Proper per-trial reset at t=0 and every trial boundary (when='start')
# - Tiny noise at reset to avoid deterministic same-winner attractor
# - Decision decoding uses SpikeMonitor counts in stimulus window (no rate smoothing bleed)
# - Connectivity is actually sparse (p_ee < 1)

# No Python callbacks, no network_operation. Standalone-safe.
# """

# from brian2 import *
# import numpy as np


# # ================================================================
# # Notebook-safe re-run (cpp_standalone limitation)
# # ================================================================
# device.reinit()
# device.activate()

# # ================================================================
# # Device selection (CPU by default, optional CUDA)
# # ================================================================
# USE_CUDA = False

# if USE_CUDA:
#     try:
#         import brian2cuda  # registers cuda_standalone
#         build_dir = 'wang_cuda_run_all'
#         set_device('cuda_standalone', directory=build_dir, build_on_run=True)
#         print("Using CUDA device:", get_device())
#     except Exception as e:
#         print("CUDA device setup failed, falling back to CPU C++ standalone.")
#         print("Reason:", e)
#         build_dir = 'wang_cpp_run_all'
#         set_device('cpp_standalone', directory=build_dir, build_on_run=True)
#         print("Using C++ standalone on CPU")
# else:
#     build_dir = 'wang_cpp_run_all'
#     set_device('cpp_standalone', directory=build_dir, build_on_run=True)
#     print("Using C++ standalone on CPU")

# start_scope()

# # ------------------------------------------------
# # Global integration time step
# # ------------------------------------------------
# defaultclock.dt = 0.5 * ms
# dt_sim = defaultclock.dt


# # ================================================================
# # Global model parameters
# # ================================================================
# # Populations
# f_E   = 0.15
# N_tot = 3000
# f_inh = 0.2
# NE    = int(N_tot * (1.0 - f_inh))
# NI    = int(N_tot * f_inh)
# N_D   = int(f_E * NE)

# # Synaptic & cellular parameters
# w_p = 1.65
# w_m = 1.0 - f_E * (w_p - 1.0) / (1.0 - f_E)

# gEE_AMPA = 0.05 * nS
# gEE_NMDA = 0.165 * nS
# gEI_AMPA = 0.04 * nS
# gEI_NMDA = 0.13 * nS
# gIE_GABA = 1.3 * nS
# gII_GABA = 1.0 * nS
# d_rec    = 0.5 * ms

# # IMPORTANT: make it actually sparse
# p_ee = 0.2  # try 0.1~0.3 (1.0 = dense)

# # External weights
# gextE = 2.1 * nS
# gextI = 1.63 * nS

# # Neuron parameters
# CmE    = 0.5 * nF
# CmI    = 0.2 * nF
# gLeakE = 25.0 * nS
# gLeakI = 20.0 * nS
# Vl     = -70.0 * mV
# Vt     = -50.0 * mV
# Vr     = -55.0 * mV
# tau_refE = 2.0 * ms
# tau_refI = 1.0 * ms

# # Reversals & time constants
# VrevE = 0 * mV
# VrevI = -70 * mV
# tau_AMPA = 2.0 * ms
# tau_GABA = 5.0 * ms
# tau_NMDA = 100.0 * ms

# # Baseline external rates (tuning knobs!)
# # If evidence is weak, these can drown it out.
# nu_ext_sel  = 200 * Hz   # was ~2400 Hz
# nu_ext_nsel = 100 * Hz


# # ================================================================
# # Integration circuit
# # ================================================================
# def make_integration_circuit(num_classes=3):
#     assert num_classes in (2, 3, 4)

#     eqsE = '''
#     dV/dt = (
#         - g_ampa * (V - VrevE)
#         - g_nmda * (V - VrevE) / (1.0 + exp(-V/mV * 0.062) / 3.57)
#         - g_gaba * (V - VrevI)
#         - gLeakE * (V - Vl)
#     ) / CmE : volt (unless refractory)

#     dg_ampa/dt = -g_ampa / tau_AMPA : siemens
#     dg_nmda/dt = -g_nmda / tau_NMDA : siemens
#     dg_gaba/dt = -g_gaba / tau_GABA : siemens
#     '''

#     eqsI = '''
#     dV/dt = (
#         - g_ampa * (V - VrevE)
#         - g_nmda * (V - VrevE) / (1.0 + exp(-V/mV * 0.062) / 3.57)
#         - g_gaba * (V - VrevI)
#         - gLeakI * (V - Vl)
#     ) / CmI : volt (unless refractory)

#     dg_ampa/dt = -g_ampa / tau_AMPA : siemens
#     dg_nmda/dt = -g_nmda / tau_NMDA : siemens
#     dg_gaba/dt = -g_gaba / tau_GABA : siemens
#     '''

#     decisionE = NeuronGroup(
#         NE, model=eqsE,
#         threshold='V > Vt', reset='V = Vr',
#         refractory=tau_refE, method='euler'
#     )
#     decisionI = NeuronGroup(
#         NI, model=eqsI,
#         threshold='V > Vt', reset='V = Vr',
#         refractory=tau_refI, method='euler'
#     )

#     # Subpopulations D1..Dk, DN
#     N_D_list = [N_D] * num_classes
#     DE_list = []
#     start_idx = 0
#     for _ in range(num_classes):
#         end_idx = start_idx + N_D
#         DE_list.append(decisionE[start_idx:end_idx])
#         start_idx = end_idx
#     decisionEN = decisionE[start_idx:]  # non-selective

#     # Block weights
#     wA_within = w_p * gEE_AMPA
#     wA_cross  = w_m * gEE_AMPA
#     wA_dn     = gEE_AMPA

#     wN_within = w_p * gEE_NMDA
#     wN_cross  = w_m * gEE_NMDA
#     wN_dn     = gEE_NMDA

#     ampa_blocks = []
#     nmda_blocks = []

#     def make_block(src, tgt, wA, wN):
#         synA = Synapses(src, tgt, model='w:siemens', on_pre='g_ampa_post += w', delay=d_rec)
#         synN = Synapses(src, tgt, model='w:siemens', on_pre='g_nmda_post += w', delay=d_rec)
#         synA.connect(p=p_ee)
#         synN.connect(p=p_ee)
#         synA.w = wA
#         synN.w = wN
#         ampa_blocks.append(synA)
#         nmda_blocks.append(synN)

#     # Di -> Di
#     for k in range(num_classes):
#         make_block(DE_list[k], DE_list[k], wA_within, wN_within)

#     # Di -> Dj (k != j)
#     for i in range(num_classes):
#         for j in range(num_classes):
#             if i == j:
#                 continue
#             make_block(DE_list[i], DE_list[j], wA_cross, wN_cross)

#     # DN self
#     make_block(decisionEN, decisionEN, wA_dn, wN_dn)

#     # DN <-> Di
#     for k in range(num_classes):
#         make_block(decisionEN, DE_list[k], wA_cross, wN_cross)  # DN -> Di weaker
#         make_block(DE_list[k], decisionEN, wA_dn,   wN_dn)      # Di -> DN baseline

#     # E -> I AMPA + NMDA
#     C_EI_A = Synapses(decisionE, decisionI, model='w:siemens', on_pre='g_ampa_post += w', delay=d_rec)
#     C_EI_N = Synapses(decisionE, decisionI, model='w:siemens', on_pre='g_nmda_post += w', delay=d_rec)
#     C_EI_A.connect(p=p_ee)
#     C_EI_N.connect(p=p_ee)
#     C_EI_A.w = gEI_AMPA
#     C_EI_N.w = gEI_NMDA

#     # I -> E, I -> I GABA
#     C_IE = Synapses(decisionI, decisionE, model='w:siemens', on_pre='g_gaba_post += w', delay=d_rec)
#     C_II = Synapses(decisionI, decisionI, model='w:siemens', on_pre='g_gaba_post += w', delay=d_rec)
#     C_IE.connect(p=p_ee)
#     C_II.connect(p=p_ee)
#     C_IE.w = gIE_GABA
#     C_II.w = gII_GABA

#     # Baseline external
#     ext_sel_groups = []
#     ext_sel_conns  = []
#     for k in range(num_classes):
#         pg = PoissonGroup(len(DE_list[k]), rates=nu_ext_sel)
#         syn = Synapses(pg, DE_list[k], model='w:siemens', on_pre='g_ampa_post += w')
#         syn.connect(j='i')
#         syn.w = gextE
#         ext_sel_groups.append(pg)
#         ext_sel_conns.append(syn)

#     extEN = PoissonGroup(len(decisionEN), rates=nu_ext_nsel)
#     extI  = PoissonGroup(NI,             rates=nu_ext_nsel)

#     synEN = Synapses(extEN, decisionEN, model='w:siemens', on_pre='g_ampa_post += w')
#     synEN.connect(j='i')
#     synEN.w = gextE

#     synI = Synapses(extI, decisionI, model='w:siemens', on_pre='g_ampa_post += w')
#     synI.connect(j='i')
#     synI.w = gextI

#     groups = {'DE': decisionE, 'DI': decisionI, 'DX_sel': ext_sel_groups, 'DXN': extEN, 'DXI': extI}
#     subgroups = {'DE_list': DE_list, 'DEN': decisionEN}
#     conns = {
#         'ampa_blocks': ampa_blocks,
#         'nmda_blocks': nmda_blocks,
#         'C_EI_A': C_EI_A,
#         'C_EI_N': C_EI_N,
#         'C_IE': C_IE,
#         'C_II': C_II,
#         'ext_sel_conns': ext_sel_conns,
#         'synEN': synEN,
#         'synI': synI
#     }
#     return groups, conns, subgroups


# # ================================================================
# # Main
# # ================================================================
# if __name__ == '__main__':
#     # Trial timing
#     stim_on  = 300.0 * ms
#     stim_off = 800.0 * ms
#     trial_runtime = 1500.0 * ms

#     REPRESENTATION = 'maxpooled'

#     stim_files = {
#         'unpooled':  '/kaggle/input/multi-choice/CCCP_decision/stim_all_unpooled.npy',
#         'pooled':    '/kaggle/input/multi-choice/CCCP_decision/stim_all_pooled.npy',
#         'maxpooled': '/kaggle/input/multi-choice/CCCP_decision/stim_all_maxpooled.npy',
#     }
#     if REPRESENTATION not in stim_files:
#         raise ValueError("REPRESENTATION must be 'unpooled', 'pooled', or 'maxpooled'")

#     stim_arr = np.load(stim_files[REPRESENTATION])  # (K, N_images, T_levels)
#     class_names = np.load("/kaggle/input/multi-choice/CCCP_decision/class_names.npy", allow_pickle=True).tolist()
#     names = np.load("/kaggle/input/multi-choice/CCCP_decision/test_image_paths.npy", allow_pickle=True)
#     y = np.load("/kaggle/input/multi-choice/CCCP_decision/y_test_labels.npy")

#     NUM_CLASSES, N_images, T_levels = stim_arr.shape
#     print(f"Loaded evidence: {REPRESENTATION}, NUM_CLASSES={NUM_CLASSES}, N_images={N_images}, T_levels={T_levels}")

#     # Build TimedArray traces
#     dt_s = float(dt_sim / second)
#     stim_on_s  = float(stim_on / second)
#     stim_off_s = float(stim_off / second)

#     steps_per_trial = int(np.round(trial_runtime / dt_sim))
#     n_steps_total   = steps_per_trial * N_images
#     print("dt =", dt_sim, "steps_per_trial =", steps_per_trial, "n_steps_total =", n_steps_total)

#     stimTA_names = []
#     for k in range(NUM_CLASSES):
#         trace = np.zeros(n_steps_total, dtype=float)
#         for img_idx in range(N_images):
#             for j in range(steps_per_trial):
#                 global_step = img_idx * steps_per_trial + j
#                 t_in_trial = j * dt_s

#                 if (t_in_trial >= stim_on_s) and (t_in_trial < stim_off_s):
#                     level_duration_s = (stim_off_s - stim_on_s) / float(T_levels)
#                     level = int((t_in_trial - stim_on_s) / level_duration_s)
#                     level = max(0, min(T_levels - 1, level))
#                     trace[global_step] = stim_arr[k, img_idx, level]  # Hz
#                 else:
#                     trace[global_step] = 0.0

#         varname = f"stimTA_{k}"
#         globals()[varname] = TimedArray(trace * Hz, dt=dt_sim)
#         stimTA_names.append(varname)

#     # Build decision circuit
#     G, C, S = make_integration_circuit(num_classes=NUM_CLASSES)
#     decisionE = G['DE']
#     decisionI = G['DI']
#     DE_list   = S['DE_list']

#     print("NE =", len(decisionE), "NI =", len(decisionI))

#     # ============================================================
#     # CRITICAL FIX: per-trial reset at t=0 and every boundary
#     # plus tiny noise to prevent deterministic same winner
#     # ============================================================
#     decisionE.run_regularly('''
#     g_ampa = 0*nS
#     g_nmda = 0*nS
#     g_gaba = 0*nS
#     V = Vl + 0.5*mV*randn()
#     ''', dt=trial_runtime, when='start')

#     decisionI.run_regularly('''
#     g_ampa = 0*nS
#     g_nmda = 0*nS
#     g_gaba = 0*nS
#     V = Vl + 0.5*mV*randn()
#     ''', dt=trial_runtime, when='start')

#     # Stimulus-driven Poisson inputs (extra on top of baseline)
#     # TUNING KNOB: if evidence is weak, increase this (e.g., 10*gextE)
#     w_ext_stim_val = 20.0 * gextE

#     poisson_inputs_stim = []
#     stim_synapses = []

#     for k in range(NUM_CLASSES):
#         rate_expr = f"{stimTA_names[k]}(t)"
#         pg = PoissonGroup(len(DE_list[k]), rates=rate_expr)
#         syn = Synapses(pg, DE_list[k], model='w:siemens', on_pre='g_ampa_post += w', delay=0.1*ms)
#         syn.connect(j='i')
#         syn.w = w_ext_stim_val
#         poisson_inputs_stim.append(pg)
#         stim_synapses.append(syn)

#     # ============================================================
#     # Monitors: use SpikeMonitor for robust per-trial decision
#     # ============================================================
#     spike_mons = [SpikeMonitor(DE_list[k]) for k in range(NUM_CLASSES)]

#     # Build Network
#     net = Network()
#     net.add(decisionE, decisionI)

#     # baseline external
#     for pg in G['DX_sel']:
#         net.add(pg)
#     net.add(G['DXN'], G['DXI'])
#     for syn in C['ext_sel_conns']:
#         net.add(syn)
#     net.add(C['synEN'], C['synI'])

#     # recurrent blocks
#     for syn in C['ampa_blocks']:
#         net.add(syn)
#     for syn in C['nmda_blocks']:
#         net.add(syn)

#     net.add(C['C_EI_A'], C['C_EI_N'], C['C_IE'], C['C_II'])

#     # stimulus inputs
#     for pg in poisson_inputs_stim:
#         net.add(pg)
#     for syn in stim_synapses:
#         net.add(syn)

#     # monitors
#     for sm in spike_mons:
#         net.add(sm)

#     # Initial conditions: keep neutral (reset handles noise)
#     decisionE.V = Vl
#     decisionI.V = Vl
#     decisionE.g_ampa = 0*nS
#     decisionE.g_nmda = 0*nS
#     decisionE.g_gaba = 0*nS
#     decisionI.g_ampa = 0*nS
#     decisionI.g_nmda = 0*nS
#     decisionI.g_gaba = 0*nS

#     # Run concatenated trials
#     total_runtime = trial_runtime * N_images
#     print(f"Running {N_images} trials concatenated: total_runtime = {total_runtime}")
#     net.run(total_runtime, report='text')

#     # ============================================================
#     # Decode per image using spike counts during stimulus window
#     # ============================================================
#     decisions = np.zeros(N_images, dtype=int)
#     spike_counts_all = np.zeros((N_images, NUM_CLASSES), dtype=int)

#     for img_idx in range(N_images):
#         trial_t0 = img_idx * trial_runtime
#         stim_start = trial_t0 + stim_on
#         stim_end   = trial_t0 + stim_off

#         counts = np.zeros(NUM_CLASSES, dtype=int)
#         for k in range(NUM_CLASSES):
#             tt = spike_mons[k].t
#             counts[k] = int(np.sum((tt >= stim_start) & (tt < stim_end)))

#         spike_counts_all[img_idx, :] = counts
#         decisions[img_idx] = int(np.argmax(counts))

#     acc = np.mean(decisions == y)
#     print("Accuracy over all images:", acc)

#     for i in range(min(10, N_images)):
#         print(f"Image {i}: {names[i]} | Pred: {class_names[decisions[i]]} | True: {class_names[y[i]]} "
#               f"| counts={spike_counts_all[i].tolist()}")

#     np.save('decisions_all.npy', decisions)
#     np.save('spike_counts_all.npy', spike_counts_all)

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
# # Decision Dynamics Diagnostics
# 
# These plots show the whole decision pipeline:
# Conv3 evidence -> selective Wang pools -> competition through inhibition/NMDA -> choice, RT, and confidence.

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.1])
    ax_ev = fig.add_subplot(gs[0, 0])
    ax_raster = fig.add_subplot(gs[1, 0], sharex=ax_ev)
    ax_cum = fig.add_subplot(gs[2, 0], sharex=ax_ev)
    ax_counts = fig.add_subplot(gs[0, 1])
    ax_evsums = fig.add_subplot(gs[1, 1])
    ax_text = fig.add_subplot(gs[2, 1])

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
# # Decision Dynamics Videos
# 
# The GIF/MP4 files are saved under `decision_dynamics_videos/`.
# On Kaggle, GIF is usually the safest format. MP4 is also attempted if `ffmpeg` is installed.

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

def make_decision_trial_video(
    trial_idx,
    out_dir="decision_dynamics_videos",
    file_format="gif",
    fps=12,
    bin_ms=25.0,
    dpi=120,
):
    """
    Animate one trial's evidence and recurrent competition.

    file_format:
      - "gif": safest on Kaggle, uses Pillow
      - "mp4": uses ffmpeg if installed
    """
    if spike_times_diag is None:
        raise RuntimeError("Spike times are unavailable. Re-run the Wang decision cell first.")
    if not (0 <= trial_idx < N_IMAGES_DIAG):
        raise ValueError(f"trial_idx must be in [0, {N_IMAGES_DIAG - 1}]")

    os.makedirs(out_dir, exist_ok=True)
    stim_window_ms = stim_off_ms_diag - stim_on_ms_diag
    rel_spikes = _trial_spikes_relative_ms(trial_idx)
    t_level = np.linspace(0, stim_window_ms, T_LEVELS_DIAG, endpoint=False)
    frame_times = np.arange(0, stim_window_ms + bin_ms, bin_ms)
    if frame_times[-1] < stim_window_ms:
        frame_times = np.append(frame_times, stim_window_ms)

    cum_counts = np.zeros((NUM_CLASSES_DIAG, len(frame_times)), dtype=int)
    for k, spk in enumerate(rel_spikes):
        spk_sorted = np.sort(spk)
        cum_counts[k] = np.searchsorted(spk_sorted, frame_times, side="right")

    pred = int(decisions_diag[trial_idx])
    true = int(y_diag[trial_idx])
    is_correct = pred == true

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])
    ax_ev = fig.add_subplot(gs[0, 0])
    ax_cum = fig.add_subplot(gs[1, 0], sharex=ax_ev)
    ax_bar = fig.add_subplot(gs[:, 1])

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

    suffix = file_format.lower().strip(".")
    if suffix == "mp4":
        if shutil.which("ffmpeg") is None:
            print("ffmpeg is not available; saving GIF instead.")
            suffix = "gif"
        else:
            writer = FFMpegWriter(fps=fps, bitrate=1800)
    if suffix == "gif":
        writer = PillowWriter(fps=fps)

    out_path = os.path.join(out_dir, f"trial_{trial_idx:04d}_decision_dynamics.{suffix}")
    anim.save(out_path, writer=writer, dpi=dpi)
    plt.close(fig)
    print("Saved:", out_path)
    return out_path

video_trials = interesting_trials if "interesting_trials" in globals() else select_interesting_trials(max_trials=3)
video_paths = []
if spike_times_diag is not None:
    for trial_idx in video_trials:
        video_paths.append(make_decision_trial_video(trial_idx, file_format="gif", fps=10, bin_ms=30.0))

    # Optional MP4 for the first representative trial if ffmpeg exists.
    if shutil.which("ffmpeg") is not None and len(video_trials):
        video_paths.append(make_decision_trial_video(video_trials[0], file_format="mp4", fps=12, bin_ms=25.0))

print("Video files:", video_paths)

# %% [code] {"jupyter":{"outputs_hidden":false}}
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
# # Load Behavioral Data

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os
import subprocess
import pandas as pd
from pathlib import Path

LOCAL_BEHAVIOR_SOURCE_PATHS = {
    "4-class": r"F:\Yashar\Projects\MATLAB\Projects\Multi-Choice project\Task_Design\data\4-class\series1",
    "3-class": r"F:\Yashar\Projects\MATLAB\Projects\Multi-Choice project\Task_Design\data\3-class\final series 1",
}

KAGGLE_WORKING_REPO = Path("/kaggle/working/MultiChoice_selected_data")
GITHUB_USER = "YasharRS"
GITHUB_REPO = "MultiChoice_project"
GITHUB_BRANCH = "analysis"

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
    Kaggle cannot see the Windows F: drive. If behavior folders are not attached
    as a Kaggle dataset, this fallback clones only the needed data folders.
    """
    path_4 = find_kaggle_behavior_dir(["4-class", "series1"])
    path_3 = find_kaggle_behavior_dir(["3-class", "final series 1"])
    if path_3 is None:
        path_3 = find_kaggle_behavior_dir(["final series 1"])
    if path_4 is not None and path_3 is not None:
        return path_4, path_3

    try:
        from kaggle_secrets import UserSecretsClient
        from urllib.parse import quote
        token = quote(UserSecretsClient().get_secret("GITHUB_TOKEN"), safe="")
        repo_url = f"https://{GITHUB_USER}:{token}@github.com/{GITHUB_USER}/{GITHUB_REPO}.git"
    except Exception as e:
        print("Behavior data was not found under /kaggle/input and GitHub token is unavailable:", e)
        print("Attach the corrected behavior folders as a Kaggle dataset or add GITHUB_TOKEN as a Kaggle secret.")
        return path_4, path_3

    if KAGGLE_WORKING_REPO.exists():
        subprocess.run(["rm", "-rf", str(KAGGLE_WORKING_REPO)], check=False)
    subprocess.run([
        "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
        "--branch", GITHUB_BRANCH, repo_url, str(KAGGLE_WORKING_REPO)
    ], check=True)
    subprocess.run([
        "git", "-C", str(KAGGLE_WORKING_REPO), "sparse-checkout", "set",
        "data/4-class/series1",
        "data/3-class/final series 1",
        "data/final series 1",
    ], check=True)

    path_4 = KAGGLE_WORKING_REPO / "data" / "4-class" / "series1"
    path_3 = KAGGLE_WORKING_REPO / "data" / "3-class" / "final series 1"
    if not path_3.exists():
        path_3 = KAGGLE_WORKING_REPO / "data" / "final series 1"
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
# # Fit Model Outputs to Subject Behavior

# %% [code] {"jupyter":{"outputs_hidden":false}}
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
    display(behavior_summary)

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
# # The End
