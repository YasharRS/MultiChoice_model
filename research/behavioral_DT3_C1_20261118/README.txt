User-selected combined behavioral preprocessing: DT method3 + C method1
2026-11-18

Selection and provenance
The user chose whole-trial DT-trigger removal and Roshan-inspired confidence
image screening for both tasks,after the six-method retrospective comparison.
Both previously frozen masks are preserved. Drop the DT-flagged original rows,
then apply the fixed confidence-image mask to the remaining rows. The operations
commute because masks are fixed. No new threshold or variance ranking is fitted.
This is a selected retrospective analysis policy,not prospective preregistration.

What is saved locally
data/behavioral_3class_DT3_C1.csv
data/behavioral_4class_DT3_C1.csv
These are actual processed CSV datasets,not only plots or summaries. The directory
uses transparent lossless NTFS compression;byte hashes were checked after
compression. Original canonical data and every earlier branch remain unchanged.
Raw human rows,excluded trial IDs and participant thresholds are not published
to Git. Public manifests bind the private datasets by path,SHA256 and byte size.

Operation
DT:remove the complete15three-class and76four-class trials already flagged by
the locked within-participant/task upper-log3IQR rule. The same trial's choice,
RT and confidence leave the retained dataset. RT-only flags are not added to
this user-selected DT policy.
C:retain the previously frozen122/540 and162/720 high-between-person-variance
image sets. On their remaining trials,set valid_C=False and mark
C_screen_Roshan_image=True. Preserve every measured confidence number and add
raw_valid_C/raw_valid_joint for audit. The C screen affects only Canalysis;
choice,DT and RT on those retained rows remain available. valid_joint is updated
consistently for analyses requiring ALL endpoints. Recording-valid measurements
are not described as acquisition errors merely because they have high variance.

Combined counts
                             3class       4class       Total
Original trials              10800        14400        25200
Whole DTtrials removed          15           76           91
Retained choice/DT/RT rows    10785        14324        25109
Roshan Cimages screened        122          162          284
DT/C mask overlap rows            5           33           38
Cscreened retained rows       2435         3207         5642
Valid Crows                   8350        11117        19467
Images for choice/DT/RT        540          720         1260
Images for C                  418          558          976
All20participants/task remain. Minimum retained rows per image are19/18.

Integrity
Every retained original measured value,trial/image/source identity,original
order and chronology provenance is preserved byte-for-byte as a CSV field.
Only declared derived validity/preprocessing fields change and four provenance
columns are added. No row renumbering,imputation,confidence remapping,image
alteration or new scientific outlier rule is introduced. Canonical source SHA:
590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45.

Targets and limits
targets.json contains participant-balanced arithmetic DT/RT/Cmeans and human
choice target distributions byclass/noise. Choice/accuracy/DT/RT targets and
their200draw human-human margins exactly match the prior whole-DT branch.
Only combined confidence means and200fixed-mask Cdraws are newly computed.
Original common-source/independent-person sampling,seeds3003475188/3791137992,
20people/task and36sources/class are retained. Cmean error margins are
9.073140005901498 and8.713238535467113 on the0-100scale. These remain conditional
same-cohort estimates and do not account for retrospective policy selection.

Handoff to the next fit
Use dataset_manifest.json and targets.json as the selected target identity.
Do not mix old raw-data objective scores with new-data optimizer history.
Past actual costs,failed model guards and source provenance remain preserved.
The fitting objective must be registered against these exact dataset hashes
before new numerical optimization or GPU submission.

IMPORTANT:load each endpoint using its own validity mask. An accuracy/DT fitter
must NOT filter all rows by valid_joint,because that would wrongly discard valid
choice/DT observations on Cscreened images. Confidence evaluation must also mask
the corresponding native model image IDs;do not compare the Csubset of humans
to a full-corpus model Caverage. The same locked neural model,weights and
observation mapping remain unchanged by this preprocessing step.

No new model fit,observer calibration,simulation or Kaggle submission is started
here. User selection of preprocessing does not establish model acceptance.

Reproduction
Copy prepare_combined.py and protocol.json to a fresh local output folder;
create a data/ subfolder with enough free space(prefer lossless compression).
Run prepare_combined.py --input-root <local/output> --output <fresh-folder>
using the existing project numerical Python with NumPy/SciPy. Prior sealed
six-method and three-way private artifacts must be available with matching
hashes. Configure BASE for a different workstation. Existing CSVs/manifests
are never overwritten. Independently review outputs before changing any fitter.
