# Pseudo-labels for a lightweight lung nodule classifier on LUNA16

Code, settings, study protocol, trained weights, results and figures of a controlled study on all 888 LUNA16 CT scans. The question: do pseudo-labels from unlabelled scans help a 13,000-parameter 3D network (LiteNoduleNet3D) tell lung nodules from false marks? The manuscript is in preparation.

**Research code only. Not a medical device and not for clinical use.**

## Main results

CPM is the LUNA16 score: the mean sensitivity at 1/8 to 8 false positives per scan. Five-fold cross-validation by patient; 5% of the training scans labelled; mean of two random draws of labelled scans.

| Training | CPM | Change against the reference (95% CI) |
| --- | --- | --- |
| Labelled scans only, trained equally long (reference) | 0.615 | |
| Prevalence-matched pseudo-labels (proposed) | 0.621 | +0.006 (−0.002 to +0.013) |
| FixMatch | 0.614 | −0.001 (−0.008 to +0.006) |
| Mean Teacher | 0.610 | −0.006 (−0.014 to +0.001) |
| Balanced top-K pseudo-labels | 0.604 | −0.011 (−0.020 to −0.004) |
| Fixed confidence threshold | 0.601 | −0.015 (−0.022 to −0.007) |
| True labels of the same scans (ceiling) | 0.660 | +0.045 (+0.035 to +0.054) |

- No method reliably beat extra supervised training.
- With all scans labelled, LiteNoduleNet3D reaches 0.747. The same layout with standard convolutions (211,594 parameters) reaches 0.804.
- With nodules moved off centre, integrated gradients, occlusion and SHAP pointed at the nodule in 82% to 89% of cases, Grad-CAM on the last layer in 5%.

## Contents

| Folder | What it holds |
| --- | --- |
| `code/` | All scripts, settings and tests. Start with [`code/README.md`](code/README.md). |
| `code/PROTOCOL.md` | The study plan, with dated amendments |
| `code/TUNING_LOG.md` | Every tuning run |
| `results/` | Scores of every run, statistics and tables |
| `weights/` | Trained networks (PyTorch) |
| `figures/` | Figures as PNG and PDF |

Not included: the CT data (public, see below), the scores of every single candidate (183 MB, needed to repeat the bootstrap without retraining), and the two scripts that only assemble the manuscript text (`paper/design_text.py`, `paper/render.py`). `finish_main.sh` and `after_main.sh` call these two, so remove those calls before running them. The shell scripts expect Python at `$S/mm/root/envs/ct/bin/python`; change `PY` at the top of each to your own.

## Data and credits

The CT scans and the radiologists' annotations come from the LIDC-IDRI collection of The Cancer Imaging Archive (https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), licence CC BY 3.0. `figures/fig_maps` shows cropped, resampled slices from it with outlines and heat maps added. Candidate locations and reference nodules come from the LUNA16 challenge (https://luna16.grand-challenge.org).

The authors acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI Database used in this study.

The code was written with Claude (Anthropic).
