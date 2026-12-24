# Visual processing from learned weights to early decisions

- ID | A37
- Status | Reported
- Context | R10 visual network, steps 3.1–3.5, A35 and N01

## Analysis

We checked the two trained networks, first events at 90,000 Conv3 sites on 1,260 images, category preference, fixed pool membership and visual similarity. We matched sensory inputs to the early Wang activity across all 35 conditions and ten circuit repeats. Visual activity is measured once per image.

## Finding

From 68% to 92% replacement, the fraction of sites active by bin 5 fell from 46.20% to 17.94% with three choices and from 58.89% to 35.22% with four. The decline held for every object. Among sites responding to the same view at both levels, average first events shifted later by 7.27 and 4.12 bins. The early target advantage also weakened at the input and circuit stages.

## Limits

The networks had seen other views of every evaluation object. Human choices influenced population selection. Full evaluation activity traces for Conv1 and Conv2 were unavailable. Input and circuit associations describe the fitted system.

## Evidence

- [Five-page illustrated report](<files/vision.pdf>)
- [Findings, scope and reproduction](<README.md>)
- [Image encoding and trained checkpoints](<learning.md>)
- [Onset and category similarity](<representation.md>)
- [Early circuit comparison and cow error decomposition](<bridge.md>)
- [Training and weight changes — PDF](<files/learning.pdf>)
- [Training and weight changes — SVG](<files/learning.svg>)
- [Time course and category preference — PDF](<files/onset.pdf>)
- [Time course and category preference — SVG](<files/onset.svg>)
- [Selectivity and shared sites — PDF](<files/pools.pdf>)
- [Selectivity and shared sites — SVG](<files/pools.svg>)
- [Similarity and matched images — PDF](<files/geometry.pdf>)
- [Similarity and matched images — SVG](<files/geometry.svg>)
- [Early input and the cow example — PDF](<files/evidence.pdf>)
- [Early input and the cow example — SVG](<files/evidence.svg>)
- [View and object coverage](<files/learning_summary.csv>)
- [Weights by layer](<files/learning_layers.csv>)
- [Winner events, thresholds and weight change](<files/learning_channels.csv>)
- [Recorded validation summaries](<files/learning_probe.csv>)
- [Condition estimates and silence](<files/representation_profile.csv>)
- [First events across all bins](<files/representation_time.csv>)
- [Changes by category and object sensitivity](<files/representation_change.csv>)
- [Onset changes on identical site and view pairs](<files/paired_onsets.csv>)
- [Paired object intervals and omission checks](<files/object_changes.csv>)
- [Rank and preference stability](<files/stability.csv>)
- [Pool membership and spatial selectivity](<files/pool_preference.csv>)
- [Response matrix, totals and percentages](<files/pool_response.csv>)
- [Shared units and Jaccard indices](<files/overlap.csv>)
- [Number of memberships per site](<files/multiplicity.csv>)
- [Cosine similarity over time](<files/representation_similarity.csv>)
- [Category pairs and human confusions](<files/representation_pairs.csv>)
- [Raw and centered associations](<files/representation_correspondence.csv>)
- [Identical cow images across tasks](<files/matched_cow.csv>)
- [35 matched conditions](<files/vision_cells.csv>)
- [Sensory shares and response counts by alternative](<files/option_shares.csv>)
- [Input and circuit activity through 101.7 ms](<files/early_circuit.csv>)
- [Object associations and sensitivity](<files/early_association.csv>)
- [Cow example at three time cutoffs](<files/cow_timing.csv>)
- [Training checks code](<learning.py>)
- [First events and similarity code](<representation.py>)
- [Selectivity and stability code](<selectivity.py>)
- [Sensory input and circuit checks code](<bridge.py>)
- [Figure generation code](<plots.py>)
- [Report assembly code](<report.py>)
- [Python dependencies](<requirements.txt>)
