# Three-choice GPU notebook

[Open the sanitized notebook](Wang_142_Prelocked_Fresh_R10_20261122.ipynb) to inspect the historical 142-membership experiment. It covers 540 images and ten independent repeats. To reproduce the paper's numerical results from saved spikes, follow the [offline replay guide](../../publication/r10/README.md).

## Inspect the bundle

Run the notebook with its default settings in a clean Python 3.12 environment. The inspection cell checks the Base64 archive and all 43 files listed in its manifest in memory. The launch cell defaults to disabled. No installation, network connection, GPU job or output directory is needed in this mode.

The public copy replaces eight workstation path keys and two local file references with basenames, removes an internal operator note and rebuilds affected integrity checks. Historical metadata describes the original private execution. The embedded sources, input arrays, seeds, settings and readout rules are preserved. Human reference values are aggregates. The original notebook and restricted data stay in the private archive.

## Historical launch behavior

The last cell contains the original launch code behind an explicit switch. Enabling it starts a **new** experiment, installs Brian2 and Brian2CUDA, and downloads CUDA support on a Linux Kaggle runtime with internet access and two T4 GPUs. Use a disposable runtime without secrets or participant data. The launcher can run for up to six hours and archives logs and runtime paths. Inspect those outputs before sharing them.

The historical code can report a worker batch count in the combined manifest and encounter a NumPy serialization issue at the reporting step. The published [replay and simulation tools](../../publication/r10/README.md) handle these issues separately. The launch code was preserved for review. No new GPU result is claimed.
