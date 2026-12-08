# EEG biomarkers of Alzheimer's disease and frontotemporal dementia

Subject-level classification of resting-state EEG from patients with Alzheimer's disease (AD),
frontotemporal dementia (FTD) and healthy controls (CN), with controls for age, sex and
muscle artifacts. Python, MNE-Python, scikit-learn.

![Mean power spectra by group](results/psd_by_group.png)

## Summary

- Spectral band-power features separate AD and FTD from controls well above chance
  (balanced accuracy 0.79 and 0.74, nested cross-validation).
- The result holds after adjusting for age and sex and in sex-balanced subsamples.
- AD and FTD could not be reliably separated from each other.
- Higher beta/gamma power in FTD is an exploratory finding; muscle contamination could not be ruled out.

## Dataset

OpenNeuro [ds004504](https://openneuro.org/datasets/ds004504): resting-state, eyes-closed EEG,
88 subjects (36 AD, 23 FTD, 29 CN), 19 scalp electrodes (10-20), 500 Hz, 5-21 minutes per recording.
The analysis uses the preprocessed recordings distributed in `derivatives/`, which the
dataset authors describe as cleaned of artifacts (see the dataset paper for the exact steps).
MMSE is not used as a feature.

| Group | n | Age (mean ± SD) | Female |
|---|---|---|---|
| AD | 36 | 66.4 ± 7.9 | 67% |
| FTD | 23 | 63.7 ± 8.2 | 39% |
| CN | 29 | 67.9 ± 5.4 | 38% |

Reference: Miltiadous et al. (2023), *Data* 8(6):95, https://www.mdpi.com/2306-5729/8/6/95.

Dataset: OpenNeuro ds004504, version 1.0.9, https://doi.org/10.18112/openneuro.ds004504.v1.0.9

## Methods

- **Epoching**: 4 s epochs, 50% overlap.
- **Features** (one vector per subject, median across epochs): relative power in five bands
  (delta, theta, alpha, beta, gamma) and spectral entropy per channel, theta/alpha ratio per channel
  (133 features). Relative powers are log10-transformed.
  Secondary set: alpha features corrected for the aperiodic 1/f component
  (exponent, offset, peak height, peak frequency, peak area).
- **Classifier**: standardisation, ANOVA feature selection (k = 20), class-balanced
  L2 logistic regression (C = 0.5).
- **Validation**: every subject is one row, so all splits are subject-wise. Scaling and feature
  selection are fitted inside each training fold. Main results use nested cross-validation
  (5 outer x 5 repeats; k in {5, 10, 20, 40} and C in {0.05, 0.2, 1} tuned in the inner loop).
- **Uncertainty**: permutation test (500 label permutations) and bootstrap over subjects
  (2000 resamples) on out-of-fold predictions.
- The primary analysis (band-power features, logistic regression) was fixed before looking at results.

## Results

Main analysis, band-power features:

| Task | n | Balanced accuracy (nested CV) | AUC (nested CV) | Fixed parameters: bal. acc. [95% CI], permutation p |
|---|---|---|---|---|
| AD vs CN | 65 | 0.79 | 0.85 | 0.77 [0.65, 0.87], p <= 0.002 |
| FTD vs CN | 52 | 0.74 | 0.80 | 0.73 [0.60, 0.85], p = 0.004 |
| AD vs FTD | 59 | 0.63 | 0.64 | 0.65 [0.52, 0.77], p = 0.048 |
| AD vs FTD vs CN | 88 | 0.55 | 0.73 | 0.55 [0.45, 0.66], p <= 0.002 |

Chance level is 0.50 (0.33 for three classes). Bootstrap intervals only resample subjects and
are optimistic. The AD vs FTD result does not survive the controls below.

### Age and sex

AD is 67% female, CN and FTD about 61% male.

| Task | Age + sex only | EEG only | EEG + age + sex | EEG, sex-balanced subsamples |
|---|---|---|---|---|
| AD vs CN | 0.61 | 0.77 | 0.74 | 0.74 ± 0.04 (n = 46) |
| FTD vs CN | 0.58 | 0.71 | 0.71 | 0.69 ± 0.05 (n = 46) |
| AD vs FTD | 0.59 | 0.65 | 0.64 | 0.57 ± 0.06 (n = 42) |
| AD vs FTD vs CN | 0.43 | 0.53 | 0.54 | 0.51 ± 0.04 (n = 63) |

### Feature sets (nested CV, balanced accuracy)

| Task | Band powers | Aperiodic + alpha | Combined |
|---|---|---|---|
| AD vs CN | 0.79 | 0.77 | 0.79 |
| FTD vs CN | 0.74 | 0.63 | 0.68 |
| AD vs FTD | 0.63 | 0.60 | 0.60 |
| AD vs FTD vs CN | 0.55 | 0.52 | 0.52 |

The aperiodic-corrected features did not improve on band powers.

## Exploratory analyses

All analyses that were run are reported. These were run on the same 88 subjects after the main
analysis, so the best values are optimistically biased and should not be read as performance estimates.

- **Feature families** (`scripts/12_feature_families.py`): AD vs CN information is spread across
  bands. For FTD vs CN, beta + gamma gave the highest value (0.80).
- **Topographic maps** (`scripts/13_topomaps.py`): AD shows lower posterior alpha and beta and higher
  theta over most of the scalp; FTD shows a similar but narrower posterior alpha reduction.

![Topographic maps of group differences](results/topomaps_group_differences.png)

- **Muscle artifact check** (`scripts/14_muscle_artifact_check.py`): the beta/gamma signal for
  FTD vs CN was not confined to peripheral channels (central 0.84, peripheral 0.73, all 0.80),
  but frontal channels are also exposed to muscle activity and a few patients show very high gamma
  on several channels. For AD vs FTD, the weak signal was present only in peripheral channels
  (0.67) and disappeared in central ones (0.49).

## Limitations

- 88 subjects from a single recording site, no external validation; confidence intervals are wide.
- Relative band powers are compositional: a drop in alpha raises the other bands.
- Age and sex are partly unbalanced between groups; medication and other clinical variables are not available.
- 19 channels only; muscle and ocular contamination cannot be fully excluded.
- Not a diagnostic tool.

## Reproducing the results

```bash
pip install -r requirements.txt
openneuro-py download --dataset=ds004504 --target_dir=data/ds004504
python scripts/01_explore_data.py
# ... run scripts 02-14 in numerical order
```

Intermediate results are in `results/`; `results/features.csv` allows rerunning the classification
without downloading the dataset (scripts 05-08, 10-12). Tested with Python 3.14.

## Repository structure

```
src/        data access, preprocessing, features, evaluation, nested CV
scripts/    numbered analysis steps (01-14)
results/    tables and figures
```

## License

MIT