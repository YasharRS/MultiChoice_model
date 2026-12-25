# A human benchmark for rival selection

A person choosing the wrong option can still agree with another observer about *which* alternative looked plausible. We asked how often two groups of people agreed, and how much of that agreement was specific to a particular image. We used the same R10 data as [A45](../A45_rivals/README.md). No parameters changed.

## Results on the same images

| Choices | Pair | Same image (%) | Within-condition reference (%) | Excess (pp) | Object bootstrap 2.5th to 97.5th percentiles (pp) |
|---|---|---:|---:|---:|---:|
| 3 | Human vs human | 50.55 | 49.90 | 0.65 | -1.02 to 2.16 |
| 3 | Human vs Wang | 48.74 | 49.59 | -0.86 | -3.05 to 1.62 |
| 4 | Human vs human | 48.09 | 43.90 | 4.19 | 0.80 to 7.26 |
| 4 | Human vs Wang | 34.62 | 31.50 | 3.12 | -1.32 to 7.33 |

The raw difference between human-human and human-Wang agreement was 1.81 percentage points with three choices and 13.48 with four. Subtracting each pair's own reference reduced these differences to 1.50 and 1.07 points. The paired object resampling ranges were -1.48 to 4.09 and -2.96 to 5.41. In particular, a positive human-human excess on shared images in the four-choice comparison does not establish a human advantage in the paired contrast. The raw difference remains relevant to which alternatives attracted errors overall.

## Calculation

1. Use the A45 loader and its original checks against A40. A named error is an incorrect response to a specific alternative. Correct responses and timeouts do not contribute. No confidence mask is applied. Using NumPy default_rng with seed 48000 plus the choice count, draw 4,096 random 10 versus 10 partitions. Each group has the same number of potential respondents as the model has repeats. Realized error counts vary.
2. Retain an image only when both halves and the model each have at least one named error. For each source normalize the counts across named rivals to sum to one. The dot product of two vectors gives the match probability for independently drawn named errors. This integrates over draws exactly, so a source with more errors receives no extra image weight. Compare halves A and B, then average the A versus Wang and B versus Wang probabilities. No single model repeat is paired with a person.
3. For each pairing, compute the reference as the dot product of the two mean vectors within each target by replacement cell. This is the expectation over all random alignments of image profiles within that cell, including fixed points. It preserves each source's tendency to choose particular rivals. The reference can differ substantially across pairings. Weight cells by eligible images. A singleton has zero excess. Average each statistic over partitions. The primary contrast is human-human excess minus human-Wang excess. A45 pooled all 20 people and required an error from just one of them, so its eligible images and estimates differ.
4. For 2,000 draws sample whole objects with replacement within each category, carrying their views and replacement levels together across sources. Draw from all 29 or 39 objects. Weight profiles by object multiplicity, recompute the reference, and average over 64 randomly selected partitions per draw (seed 48100 plus the choice count). The reported ranges include Monte Carlo variation and condition on participants, simulation repeats, screening and model selection. They are exploratory, pointwise and unadjusted for multiple analyses.

## Sensitivity

Each partition retained on average 204.6 images from 28 objects with three choices, and 91.6 images from 23.8 objects with four. The latter included 88.5 images on average in cells with more than one image. Requiring two named errors in each source left 176.7 and 57.3 images, with contrasts of 2.55 and 1.62 points. Excluding singletons gave 1.50 and 1.11 points. Excluding the three-choice observer with conflicting schedule metadata yielded 1.59 points. Other within-category alignment issues cannot be excluded.

The human-only rows remove the model eligibility requirement. Across an average 499.5 and 332.7 images, human-human excess was 2.11 and 5.40 points. These are different sets of images. The blank model columns are intentional.

In sensitivity.csv the random_partition ranges describe variation across splits, not sampling intervals. Omit-one rows repeat the comparison with each person or model repeat removed in turn (512 partitions per omission). With 19 people, each partition randomly leaves one out to obtain two groups of nine. The output summarizes the distribution over omissions without identifying people. Images and objects are counts per partition. Bootstrap image counts include repeated copies. Match and reference are percentages, excess and differences are percentage points.

## Reproduction

From this directory run the following with NumPy and the authorized screened DT3/C1 directory in the same row order as A45. The script verifies the first partition by enumerating the full within-cell pairing matrices. Only aggregate tables are written. The second command uses synthetic and published aggregate data and requires no human records.

    python -B agreement.py --human INPUT --out rebuilt
    python -B check.py
