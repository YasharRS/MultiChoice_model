Public model assets — same four recorded Wang versions, 19 November 2026

این پوشه وزن‌ها، ویژگی‌ها و ورودی‌های مدل را واقعاً داخل Git نگه می‌دارد؛
فایل‌ها LFS pointer یا اشاره‌گر به فایل محلی نیستند.
هیچ CSV انسانی، پاسخ فردی یا هدف رفتاریِ تصویر‌به‌تصویر در این بسته نیست.

weights/3class_SNN.net and 4class_SNN.net:
  exact frozen trained SNN state_dicts, 18,101,469 bytes each.
features/3class_phi.npy: float64[540,30,256], 33,177,728 bytes.
features/4class_phi.npy: float64[720,30,256], 44,236,928 bytes.
features/*_provenance.json:
  stimulus ordering/classes/noise and frozen model/threshold identities;
  private human-fitting contexts are omitted.
inputs/t11_wang_model_only.bin and W0_wang_model_only.bin:
  model-only versions of the v50 capsules. The old objective_summary.json and
  hosted_study.json human-derived summaries are deliberately removed.
  Every retained model source/input/fixture member is byte-identical to the original.
inputs/K3_half_evidence.npy and K3_original_technical_evidence.npz:
  same frozen K3 sensory evidence, with no human response targets.
inputs/K3_parent_model_cache.zip:
  all404 attested native cache files required by supplied_K3, with SHA256 pins;
  neural/model files only. Executables inside are archived, not executed by packaging.

PARAMETERS AND CONDITIONS

The exact physiological parameters, connector weights, RFF settings, seed/slot plans,
DT/confidence maps, environment receipts and source archive remain in the adjacent
  ../four_wang_versions_20261119/
The current public model inputs are in THIS directory; the old bundle's original
private-capsule paths describe historical provenance, not missing public assets.

PUBLIC REPLAY NOTEBOOKS

notebooks/supplied_K3.ipynb — your supplied three-class version
notebooks/latest_K3.ipynb   — half-correction/tauE24 three-class version
notebooks/supplied_W0.ipynb — your supplied four-class version
notebooks/latest_W0.ipynb   — later four-class physiological parameter point

On Kaggle, attach the matching model-only .bin from inputs/, enable Internet and
T4x2, then use the notebook. supplied_K3 additionally needs K3_parent_model_cache.zip.
That notebook relocates the exact cached files to session scratch and calls the
unchanged attestation/copy routine, so it needs no old private parent notebook mount.

These wrappers differ from the historical notebooks only in packaging/setup:
  - model-only input filename and capsule/package checksums;
  - an assertion requiring that human aggregate targets are absent;
  - supplied_K3's storage location for the same verified model cache.
The model overlays, input values, physical parameter sets, decision rule and planned
random streams are unchanged. Historical notebooks and original private capsules
are preserved separately. The new outer package identity is explicit in manifest.json.
RESUME_FROM is empty. Do not resume a historical-package output under a new wrapper.

These notebooks replay finite registered R1 point comparisons. They are NOT an
open-ended fitter and do not calculate cost from private human data in Kaggle.
Measuring new fitting error still requires the separately held private human data.

VERIFY AFTER DOWNLOAD OR CLONE

  python verify.py

Verification uses only this folder plus Python stdlib: asset hashes, capsule member
hashes, feature headers, checkpoint ZIP integrity, all404 model cache hashes and
notebook syntax. It does not load a pickle, compile CUDA or run the model.
Native replay still needs the recorded compatible GPU environment; a fresh GPU
run was not performed as part of this storage/publication change.

Original model arrays and weights were kept byte-exact. No fitting results or model
parameters were changed. Human raw data and private per-image targets were not added.
