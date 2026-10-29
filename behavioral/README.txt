Human trial audit (local, read only)

The behavioral package does not fit a decision model. It converts existing main
MAT result arrays into an explicit trial table, matches exact source-image/noise
IDs to frozen Vision manifests, and records deterministic reserved groups.

Use the separate local environment listed in requirements-local.txt. Importing
behavioral.contract does not require SciPy or start any analysis.

  python tools/audit_human_behavior.py --source-repo <pinned checkout>
      --vision-inventory-root <extraction artifact_inventory> --output <new folder>

The supplied checkout must be pinned to the explicit analysis commit. Git blob
hashes bind results, source, session names and spreadsheet metadata. No acquisition
commit is invented: historical result files do not record the task commit.

reaction_time_s and decision_time_s retain GetSecs differences in seconds. Their
timer starts after the mask/cursor reset; RT ends at a valid confidence-arc click,
and DT at the first cursor departure beyond the task radius. Neither field is
image-onset human RT or a pure neural-boundary time. No RT-minus-DT nondecision
time is computed. Confidence retains the source angular scale 0 to 100; there is
no empirical min/max scaling or conversion inferred from value magnitudes.

Task labels are one based. Vision labels are zero based. Four-class task order
cow/car/cup/pear is explicitly mapped to Vision car/cow/cup/pear. Noise fractions
come from the decimal suffix in the actual image filename.

Session block names take precedence when available, and the full block label
sequence must match the result MAT before any names in that block are accepted.
Any contradictory spreadsheet is retained as an explicit alternative/conflict.
Without a session container, the historical metadata worksheet is used and its
full block-label sequence is checked. No coincidental per-row class agreement
rescues a globally inconsistent block permutation.

Every result row is retained. Missing values, unmatched images, ambiguity,
invalid responses, timing inconsistencies and provenance limitations are flags.
Source-image reservations group every noise variant together, including source
images shared across tasks. Subject groups are task-qualified; observed task
subject numbers are disjoint. Seed 0 and SHA256 group ranking select ceil(20%)
held-out groups. Tables retain all four subject/source holdout combinations.

Historical three-class files lack trialOrder. Their identity order follows the
inspected task source and is flagged; it is not silently claimed to be recorded.
