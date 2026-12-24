# R10 results across the visual and decision stages

## A41 review

Every one of the 35 conditions reconciled across 64 numeric fields. The 25,109 screened human trials and 12,600 model paths have different denominators. Model timeouts are separate from resolved errors.

| Task | Resolved errors | Same chosen rival led at all three stages | Timeouts |
| --- | ---: | ---: | ---: |
| Three classes | 1,914 | 1,641 (85.7%) | 147 |
| Four classes | 941 | 433 (46.0%) | 256 |

The three stages are Conv3 event counts, accumulated input and the recent 50 ms of selective Wang activity at decision. The circuit determines its own decision time. This agreement is descriptive and cannot identify where an error was caused. The original [A41 report](A41_origins.pdf) also separates timing and confidence discrepancies. The verified tables and figures required no numerical correction.

## Changes in the first two layers

Values below are image-weighted means at each endpoint. Each category contributes 36 images. Within each row the first number is at 68% replacement and the second at 92%.

| Task | Layer | Active sites by bin 30 (%) | Active by bin 5 (%) | Mean first bin among active sites |
| --- | --- | ---: | ---: | ---: |
| Three classes | Conv1 | 1.99 → 0.56 | 0.23 → 0.08 | 15.32 → 16.86 |
| Three classes | Conv2 | 67.84 → 42.42 | 36.76 → 13.39 | 6.90 → 12.55 |
| Four classes | Conv1 | 4.24 → 1.60 | 0.29 → 0.13 | 16.80 → 17.79 |
| Four classes | Conv2 | 78.31 → 62.32 | 48.20 → 24.96 | 6.20 → 10.19 |

Both layers lost active sites in every object average, covering all 29 three-class and 39 four-class objects. Conv2 onset was later for every object. Conv1 onset was later for 29 of 29 and 33 of 39. The differences in layer geometry, pooling and response conditioning prevent interpreting cross-layer differences in bin number as elapsed transmission time.

After equal weighting of objects within categories, the mean loss of active Conv2 sites was 25.40 percentage points in the three-class task (95% object bootstrap interval 21.21–29.94) and 15.83 in the four-class task (12.90–18.99). At 92%, an average of 99.73% and 100% of Conv2 channels still fired somewhere. The spatial extent of responses changed even when almost every channel participated.

## What category information survived?

In the four-class task at 68%, the normalized Conv2 channel profile supported 70.28% accuracy in a nearest-centroid probe, compared with 36.11% using total activity. At 92% these figures were 46.56% and 40.90%. In the three-class task the normalized profile scored 47.41% and 36.16%, compared with 49.95% and 43.75% from total activity. This comparison describes a particular probe without spatial coordinates. The decoders were fitted separately at each level, so the results cannot establish transfer across noise levels.

## Relation to human behavior

Early Conv2 coverage and human accuracy had Spearman correlations of 0.686 across 15 three-class conditions and 0.672 across 20 four-class conditions. Pearson correlations between residuals after removing additive category and noise effects were −0.245 and 0.449. The two statistics use different scales. Neither establishes an independent predictive contribution of Conv2. The data provide a reason to examine matched images within conditions before attributing the human pattern to a network mechanism.

## Validation limits

The 35 example images used previously gave exact Conv1 first-bin agreement and at least 99.9977% Conv2 agreement per image, including silence. The reference here is an earlier CPU reconstruction. Only Conv3 has directly archived first-spike bins. The figures and tables describe the existing R10 inputs and fitted parameters.
