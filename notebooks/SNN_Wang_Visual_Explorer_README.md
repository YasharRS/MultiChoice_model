# SNN → Wang visual explorer

Private Kaggle notebook: https://www.kaggle.com/code/yasharrs/snn-to-wang-weights-pca-and-neural-decisions

This read-only notebook explains the protected reviewed model identities using
saved outputs. It performs no training, fitting, new SNN extraction, or Wang simulation.
It includes exact Conv1–3 weights and channel inspection; clean-TRAIN-fitted image
PCA and channel-profile PCA in 2D/3D; the actual 256×K connection matrices;
35 original TEST images across five noise levels with raw evidence, static-TRAIN
normalization, sensory Poisson rates and actual Wang population dynamics;
regional feature-deletion overlays, first-event activity and input balance.

Important distinctions:

- Input schedules are Poisson rates (Hz/neuron), not recorded electrical currents (nA).
- PCA channel points represent 400 channel profiles, not all 90,000 spatial neurons.
- Connection weights act on fixed nonlinear RFF features after 3×3 regional sum pooling.
- Overlays are schematic projections of Conv3 feature-region deletion. They are not
  Grad-CAM, exact pixel localization, or re-simulated decision interventions.
- K3 illustrates its human-TRAIN source_0 head at contrast .25/native R1. K4 illustrates
  its visual-TRAIN reference/native R10 identity, repeat 0. The two identities do not
  have identical connector supervision/training histories. Neither is a fully accepted human fit.
- No raw human subject records or credentials are uploaded.

Use **Run All** on Kaggle. Rotate the interactive 3D figures, or change arguments to
`inspect_kernel`, `inspect_image` and `plot_source`. Static panels remain usable
without widgets. Generated PNG/SVG/HTML and PCA coordinates are saved in notebook outputs.

The immutable private capsule is `yasharrs/snn-wang-explorer-66c54fd60832`, version 1.
Its source archive SHA256 is
`66c54fd6083215574946f8fc2372fe325d4ca61dc3c5a388ea191090a39c7b45`.
Kaggle expands the ZIP; every extracted payload is checked against its inventory.

Builder: `tools/build_snn_wang_explorer.py`; readable cells:
`tools/snn_wang_explorer_notebook.py`; independent dense evidence replay and complete
local execution: `tools/verify_snn_wang_explorer.py`; isolated private publisher:
`tools/publish_snn_wang_explorer.py`.
