# SNN → Wang visual explorer

Private Kaggle notebook: https://www.kaggle.com/code/yasharrs/snn-to-wang-weights-pca-and-neural-decisions

The canonical notebook in this branch matches the source of private Kaggle version 10.
The size-sweep section uses individual R-STDP Conv3 sites ranked on visual TRAIN and compares
the original 3,600-site class pool with all 90,000 sites. It sweeps powers of two
and reports how well first-spike counts separate the target class from its
hardest rival on visual TEST. Run the section to regenerate the nine-page PDF
and the interactive first-spike explorer from the saved aggregate data.
The [size sweep record](../research/CONV3_RSTDP_SIZE_SWEEP_20261115.json) pins
the checkpoints, notebook revision, and ordered sites at each observed peak.
Sizes that peak on these TEST views are exploratory. Performance on new images
can be assessed after choosing sizes on a separate validation split.

The R-STDP v5 section plots the sensory Poisson input rates in hertz for the
preliminary R-STDP configurations `v506` (three choices) and `v519` (four choices).
It saves the two 30-bin figures and a figure of mean input rates by noise level.

The final section plots the frozen T11 and W0 input rates against the 30 stored
step numbers. It marks the step where the correct channel takes a sustained lead
and saves separate PNG and vector PDF figures for both models.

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

Original capsule and base notebook builder: `tools/build_snn_wang_explorer.py`; readable base cells:
`tools/snn_wang_explorer_notebook.py`; independent dense evidence replay and complete
local execution: `tools/verify_snn_wang_explorer.py`; isolated private publisher:
`tools/publish_snn_wang_explorer.py`.
