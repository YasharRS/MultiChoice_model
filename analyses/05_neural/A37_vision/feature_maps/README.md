# R10 feature maps across five noise levels

[Seven comparison sheets](figures/R10_clean_and_noisy.pdf) · [All figures and numerical arrays](https://github.com/YasharRS/MultiChoice_model/releases/download/r10-feature-maps-v1/R10_corrected_figures.zip) · [Visual processing report](../)

Each sheet starts with a **clean training image** and a **clean test image** of a different object at the same viewpoint. The next five rows follow that same test image at 68%, 74%, 80%, 86% and 92% foreground replacement. The clean rows use the original dataset files without augmentation. Train and test refer to image sources. Both use the final model weights.

| Model | Individual PNG sheets | All 804 channels per input |
| --- | --- | --- |
| Three classes | [Cow](figures/3class_cow.png) · [Dog](figures/3class_dog.png) · [Horse](figures/3class_horse.png) | [63-page PDF](https://github.com/YasharRS/MultiChoice_model/releases/download/r10-feature-maps-v1/R10_3class_all_channels.pdf) |
| Four classes | [Car](figures/4class_car.png) · [Cow](figures/4class_cow.png) · [Cup](figures/4class_cup.png) · [Pear](figures/4class_pear.png) | [84-page PDF](https://github.com/YasharRS/MultiChoice_model/releases/download/r10-feature-maps-v1/R10_4class_all_channels.pdf) |

![Three-class cow responses from clean inputs through 92% foreground replacement](figures/3class_cow.png)

## Reading the maps

Orange marks early spikes, blue marks later spikes and dark navy marks silent sites. Bins 1–30 give event order. The overview shows every Conv1 channel and fixed channel IDs 0, 133, 266 and 399 in Conv2 and Conv3. Each Conv1 thumbnail displays the earliest event per 2 × 2 block. Channel IDs are specific to a layer and model.

The full atlases preserve all 4 × 262 × 262, 400 × 30 × 30 and 400 × 15 × 15 responses per input. Bookmarks group pages by category, layer and condition. These 49 model inputs illustrate individual examples. Use the [full analysis](../analysis.md) for population estimates.

## Data and verification

Only noisy test Conv3 uses archived R10 first spikes. All other maps are approximate CPU reconstructions using the final weights, gray-background preprocessing and checkpoint thresholds. Subnormal weights were flushed to zero during the CPU calculation. Numerical rounding and tie ordering may affect spike times. The CSV agreement fields compare reconstructed and archived Conv3 bins or firing status across spatial sites, including silent sites. They measure reconstruction agreement.

- [Three-class image manifest](metadata/R10_3class_images.csv) and [four-class image manifest](metadata/R10_4class_images.csv) identify the files, source IDs, hashes and response provenance.
- The release ZIP contains the NPZ arrays. Use `map_index` to select the input in `conv1`, `conv2` or `conv3`. The remaining dimensions are channel, row and column. Zero means silent.
- [Additional paired comparisons](figures/R10_corrected_previous.pdf) preserve the original examples at [three-class 68%](figures/corrected_3class_68.png), [three-class 80%](figures/corrected_3class_80.png), [four-class 68%](figures/corrected_4class_68.png) and [four-class 80%](figures/corrected_4class_80.png). Each group now includes clean train and clean test. These separate sheets use different exemplars across noise levels. The seven primary sheets hold the test exemplar fixed.

## Rebuild the atlases

Download the [release ZIP](https://github.com/YasharRS/MultiChoice_model/releases/download/r10-feature-maps-v1/R10_corrected_figures.zip). With NumPy, Matplotlib, PyMuPDF and Arial installed, run the following command from this directory. The script checks the [release digest](metadata/release.json) before rendering the two bookmarked PDFs from the saved arrays.

```sh
python code/render_atlases.py R10_corrected_figures.zip rebuilt
```

All pages are 173.8 mm wide. Comparison sheets are 131 mm high, paired sheets are 155.8 or 191.2 mm high and full atlases are 201 mm high. The PDFs combine raster data with embedded Arial labels. The PNGs are 650 dpi.
