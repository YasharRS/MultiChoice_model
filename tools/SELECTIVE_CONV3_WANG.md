# Selective Conv3 pools for Wang

The driver uses the pinned object splits and spatial first-spike archives from
the existing Conv3–Wang study. The prior for each class is the original 16
channels at all 225 locations. Stage one ranks positive own-versus-best-rival
effects on object-fold TRAIN and tests the visual-only 16, 32 and 64 starts.
Stage two runs when no first-stage model qualifies on inner validation. It
searches all visually eligible locations from the same prior, grows the target
pool size by powers of two, and rates the proposals with human choices and a
native Wang smoke panel contained in TRAIN. If a requested size exceeds a
class's eligible count, that class can use a smaller pool. The CPU and CUDA
options use the same proxy. The final composition comes from native scores.

Each selected location contributes one event at most, in its observed bin.
The calibrated and raw controls share their feasible TRAIN mean total drive.
The calibration levels mean rates as far as each pool's physical ceiling
allows and reserves headroom for gain up to 1.2. The preview records TRAIN rate
percentiles and per-pool factors. The Gaussian arm uses paired, symmetric
truncated noise after gain and before the native Poisson input. The expanded
search always includes nonzero Gaussian noise. The final report includes a
matched noiseless diagnostic.

## Prepare, run and resume

From the `codex/new-approach` worktree, use the existing Ax runtime. Set
`$Workspace` to the folder containing the existing research tools and the
`joint_conv3_wang_20261114_v3` run. Set `$DataProject` to the sibling project
containing the frozen visual, human and native Wang runtime archives. Choose a
new `$Run` for this experiment.

```powershell
$Selective = @('--workspace', $Workspace, '--data-project', $DataProject,
    '--source-run', "$Workspace/work/joint_conv3_wang_20261114_v3",
    '--pool-file', "$Workspace/output/conv3_noise_activity_20261114.json",
    '--out', $Run)
& $AxPython -B tools/fit_selective_conv3_wang.py @Selective --prepare-only
& $AxPython -B tools/fit_selective_conv3_wang.py @Selective --watch
& $VisionPython -B "$Workspace/tools/joint_fit_gpu.py" --project $DataProject `
    --jobs-dir "$Run/jobs" --remote --watch --limit 6 --compact-below-mib 1024
```

Use `--selection-device cuda` to require a CUDA device for combination scoring,
`cpu` for the CPU implementation, or the default `auto`. `--prepare-only`
writes each fold's `rate_preview.json` without creating Wang requests. The
dispatcher receives input rates, stimulus indices and circuit settings. The
human trials, proxy targets and statistics stay local.

The held report compares the selective input with the existing visual-only
reference head on each task's protected native circuit. The starting circuits
are the historical human-tuned t11 for three-choice and W0 for four-choice.
The t11 circuit has prior exposure to part of this archive. The new pool
memberships and observers are selected afresh within each object fold. The
fixed readout and focal high-noise guards match the established native protocol.
The result directory includes pool memberships, parameters, comparisons and
paired intervals for the five-endpoint objective.

Add `--descriptive` for a separate fit that uses the human responses from the
full original archive for both selection and scoring. Use `$Run/descriptive/jobs`
for its dispatcher. Interpret `descriptive_comparison.json` as in-sample fit.
