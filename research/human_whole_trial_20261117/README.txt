Whole-trial deletion sensitivity, 2026-11-17

User requested one complete test of deleting the entire trials already flagged by slow-DT preprocessing. This uses the SAME frozen 91 IDs (15 three-class,76 four-class); no new cutoff or model-residual rule. The original dataset and the DT-only primary branch remain unchanged. This branch is not automatically adopted as primary.

A new local retained CSV physically omits91 rows and preserves every value and original order of the remaining25109 rows:10785 three-class and14324 four-class. All20people/task and all540/720images remain. Individual records and excluded IDs are intentionally not uploaded to Git. dataset_manifest.json binds these private artifacts by path and hash only.

Native Wang settings, input weights, recorded R3 paths, decisions and additive DT offsets remain frozen. No model fit, probabilistic choice decoder, DT regression or GPU run is added. These remain the archived2000-neuron/1000ms/20Hz+50ms-dwell models.

Recomputed human-human margins use the original200 common-source/independent-subject draws (20people,36sources/class;seeds3003475188/3791137992). Human plot intervals use2000draws;native intervals use3actualrepeatblocks. Missing person-image responses are handled with participant-balanced means.

Results (accuracy MAE in percentage points;DT MAE in milliseconds)
3class raw:10.7932098765 /46.5695995562
3class DT-only:10.7932098765 /46.6158292427
3class whole-trial:10.7769520603 /46.6158292427
4class raw:8.9907407407 /46.9047929914
4class DT-only:8.9907407407 /39.0661485441
4class whole-trial:8.8458071612 /39.0661485441
Whole-trial human-human accuracy limits:8.1437986579pp and6.1380552802pp. Both accuracy endpoints remain outside those limits;DT endpoints pass. Whole-trial omission adds only a tiny accuracy-score change and no further DT benefit beyond masking the same DT observations.

Interpretation
Statistical slow DT does not establish that choice/confidence are invalid. Whole-trial deletion changes the analyzed human response sample;it does not improve the native circuit. Retain the raw comparison and disclose this retrospective sensitivity analysis. Confidence scoring, when present in the report, uses the earlier frozen mapping;it was not refit.

Reproduction
Source snapshots are in source/. Copy them to a fresh LOCAL output directory outside this repository, next to the earlier human_preprocessing_20261117_01 directory, and copy protocol.json there. Run compare_whole_trial.py using the existing project NumPy/SciPy interpreter,then plot_whole_trial.py <report.json>. Configure the local BASE paths if necessary. The pinned canonical source,excluded-ID artifact,prior preprocessing helper/report,and archived native reviews must be available locally. Earlier code/policy is committed at e01a7a1c5867e2a6c5821a40265c07d6623e043e. Local source paths in receipts are provenance references,not distributed individual data.
