Frozen Conv3 -> full Wang connector comparison

No SNN retraining or human fitting. Models use reference preprocessing and the
existing, task-specific checkpoint hashes. Three-class robust and four-class
historical weights have different training histories; accuracy differences do
not isolate the number of choices.

Representations
- Global sum: first-spike event counts per channel/bin.
- Global presence: global_sum > 0 per channel/bin, not cumulative flags.
- Regional sum: nine disjoint 5x5 cells covering Conv3's 15x15 spatial grid.
  All representations retain 30 ordered bins. Regional extraction streams one
  image at a time, checks its exact global sum against the prior frozen cache,
  and never stores the full spatial tensor.

Mappings
- Soft shared: positive class-versus-other-class response contrast, normalized
  across features separately for each class. No exclusive class assignment.
- Soft temporal: the same contrast and normalization separately for each bin.
- Linear shared: Ridge on temporal sums, then apply the learned weights to
  each bin. Linear temporal: Ridge on all bins, then apply each bin's own weights.
- Ridge targets are +1 for the correct class, -1/(K-1) otherwise. Feature RMS
  scaling never centers, and the model has no intercept. Instantaneous signed
  contributions are rectified before Wang; validation measures this actual
  rectified evidence, not the original unconstrained Ridge score.
- Alpha grid: 0.01,0.1,1,10,100; grouped five-fold selection inside fitting rows.
  LSQR uses atol=btol=1e-6, max2000iterations, successful stop codes1/2 only.
  Each fit runs in a fresh one-thread subprocess with a120second wall limit.

Data separation
Seed0, stratified clean source-image groups: about80% fit,10% CPU screen,
10% GPU selection. Rounded sizes are recorded explicitly. GPU calibration uses
10images/class drawn only from its reserved groups. TEST and noisy images never
train or nominate models. CPU ranking counts zero/tied evidence as errors.
CPU nominations require balanced accuracy above chance and positive recall for
every class. Higher regularization wins otherwise equivalent linear fits.

Frozen-model transfer
CPU-nominated NPZ weights and JSON metadata are embedded verbatim into the CUDA
source bundle. SHA256 checks bind them to CPU screening. No cross-platform
re-fitting occurs before calibration. CPU evidence traces are rechecked with
rtol1e-10/atol1e-12. The initial, superseded GPU attempts re-fitted Ridge on Linux;
tiny solver differences triggered the strict evidence gate. Those attempts did
not run production decision batches and remain backed up separately.

CUDA stages
Twenty independent full2000neuron circuits/batch; float64,Euler,dt0.1ms.
Recurrent dynamics/background/NMDA/refractory behavior are unchanged. Compile
with a50-1050ms sensory gate; schedules are zero outside their actual250/500/
1000ms window. This prevents the old550ms envelope truncating longer inputs.
Gain grid2,8,16,32 uses40Hz / positiveTRAIN95thpercentile, one task/model scale.
There is no per-image or per-noise normalization and no added Gaussian noise.
Native source saturation is reported, never silently clipped.

Controls: no drive, equal40Hz, favored40*(1+.256) versus
40*(1-.256/(K-1)); the latter two are checked for every input duration.
Two best grid settings receive three confirmation repeats/image using distinct
native slots, excluding each image's original grid slot. Conditions pair their
native random streams. The executable's fixed seed1729 is reused across launches;
not every image/condition is an independent Monte Carlo trial.

Technical gate: confirmation balanced accuracy > chance, every class recall >0,
and at least80% unique decisions. Only then is the selected mapping refitted on
all cleanTRAIN, after selection, with gain/window unchanged. Only that winner
gets full clean/noisyTEST and five-slot repeats of four sources/class at clean
and highest noise. Neural times/gaps are not calibrated human RT/confidence.

Budget and operation
Assigned accounts only: yasharrs(K3), personal/yasharrshahir(K4), private GPU.
Each notebook <=onehour; all attempts count toward7200seconds/account. Default
extraction cap15minutes, calibration60minutes, TEST45minutes with unused time
carried forward subject to the onehour notebook cap. Reserve300seconds/output.
The launcher never retries notebooks automatically. A manually corrected stage
uses a new private slug and records/preserves prior attempts and elapsed time.
monitor_bridge_comparison.py only reads statuses and downloads outputs; closing
it or the terminal dashboard does not stop remote jobs.

Entry points
tools/build_bridge_comparison.py prepares immutable extract/calibrate/test jobs.
tools/kaggle_parallel_vision.py uses isolated Kagitch authentication to submit.
python -m bridge.screen performs CPU screening from a verified regional inventory.
tools/collect_bridge_comparison.py independently reconstructs saved input plans,
sensory evidence, native slots, causal readouts, selection and TEST metrics.
The existing terminal dashboard automatically discovers the latest submitted
comparison stage. Every published output is backed up with vision_artifacts.py.
