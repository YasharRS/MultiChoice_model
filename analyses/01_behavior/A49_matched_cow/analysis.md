# Same cow images, different alternatives

- ID | A49
- Status | Reported
- Context | Matched-stimulus comparison across the two fitted R10 tasks

## Analysis

We paired all 180 cow images by their registered file digests across the three-choice and four-choice tasks. We compared accuracy, cursor departure and confidence on images available in both tasks for each measure. The analysis includes nine objects, 36 source views and five replacement levels. It pairs stimuli across tasks, not people or simulation repeats.

## Finding

With the same cow images, human accuracy averaged 52.20% among cow, dog and horse and 78.34% among car, cow, cup and pear. The corresponding Wang estimates were 60.78% and 80.50%. The four-choice task had higher mean accuracy for both sources at every replacement level. Mean absolute disagreement in accuracy per image fell from 44.06 to 24.95 percentage points. The decrease held for all nine objects averaged across levels and at each level averaged across images.

## Limits

The human cohorts, alternatives, training and decision settings differed. This comparison cannot isolate the effect of adding one choice. Timing depended on response coverage. Only 91 images supported the screened confidence comparison, including just two at 92% replacement. The data informed model selection. Three-choice image assignment has residual schedule uncertainty.

## Evidence

- [Methods, contrasts and coverage sensitivity](<README.md>)
- [Paired estimates and object deletion ranges](<files/paired.csv>)
- [Available images and objects](<files/coverage.csv>)
- [Reproduce from authorized behavioral exports](<paired.py>)
- [Verify the aggregate tables](<verify.py>)
- [A37 visual activity on the same images](<../../05_neural/A37_vision/files/matched_cow.csv>)
- [A40 separate task estimates](<../A40_fit/files/images_cells.csv>)
