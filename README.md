# bp-forecasting-fhr: forecasting-based hypotension risk (FHR) score, external validation on VitalDB

Code, trained model weights and reference results for the external validation of the
forecasting-based hypotension risk (FHR) score on the open [VitalDB](https://vitaldb.net) dataset.
The model forecasts the continuous blood pressure trajectory; the FHR score is derived from the forecast.

This repository accompanies the following article:

> Blood Pressure Trajectory Forecasting versus Mean Arterial Pressure Threshold for Predicting
> Intraoperative Hypotension: Retrospective Development and External Validation without
> Case–Control Selection. Authors anonymized. Under revision.

The pipeline covers everything between the public data and the reported numbers: case selection,
waveform preprocessing, model inference, outcome definition and labelling, and the predictive
performance of FHR versus the mean arterial pressure (MAP) comparator with patient-level bootstrap
confidence intervals.

**No data are included in this repository.** VitalDB waveforms are downloaded by the pipeline from the
VitalDB server on your machine and stay in the local `data/` folder, which is excluded from version control.

By running the pipeline you use the VitalDB open dataset under its
[Data Use Agreement](https://vitaldb.net/dataset/). No registration is needed. The data are released under
CC BY 4.0: give credit to VitalDB (reference 3 below) and do not attempt to identify any individual from the data.

## Quick start

```bash
make setup     # create the Python 3.10 environment with uv (exact versions from uv.lock)
make test      # unit tests, no data needed (< 1 min)
make smoke     # whole pipeline on the first 30 candidate cases (about 2 min)
make all       # full reproduction and comparison with the reference results
```

`make all` writes every table and figure to `outputs/` and ends with a comparison against
`reference_results/` (PASS or the largest difference).

## Requirements

| | |
| --- | --- |
| OS | Linux or macOS (tested on macOS 26, Apple M5 Max) |
| Python | 3.10, installed by `uv sync`; or `pip install -r requirements.txt` |
| Memory | 16 GB RAM is sufficient |
| Disk | about 2 GB for `data/` |
| Network | the `.vital` files of 3,576 VitalDB cases are read once (at most about 55 GB transferred) |
| GPU | optional; an NVIDIA GPU (CUDA) is used when available, otherwise the CPU |

Without uv:

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m fhr all
```

## Run time

Measured on the test machine (Apple M5 Max, CPU inference, 8 parallel workers):

| Stage | Command | Time | Output |
| --- | --- | --- | --- |
| Case selection | `python -m fhr cohort` | < 1 min | `outputs/cohort_flow.csv` |
| Download and preprocessing | `python -m fhr preprocess` | 6 min (depends on the network) | `data/features/`, `outputs/cohort.csv` |
| FHR and MAP scores | `python -m fhr score` | 19 min (CPU, 8 processes) | `data/scores/` |
| Labels, metrics, figures | `python -m fhr evaluate` | 1 min | `outputs/` |
| Comparison with reference | `python -m fhr compare` | < 1 min | `outputs/comparison_with_reference.csv` |
| **Total** | `make all` | **about 30 min** | |

Every stage caches its results per case, so an interrupted run continues where it stopped.

## Where each result comes from

| Result | File in `outputs/` |
| --- | --- |
| Case selection flow | `cohort_flow.csv`, `cohort.csv` (status of every case) |
| Hypotension burden, number of data points and events | `summary.txt` |
| Event prevalence of each analysis and prediction window | `prevalence.csv` |
| AUROC and AUPRC with 95% CI, FHR − MAP differences | `bootstrap_ci_vitaldb_main.csv` |
| Sensitivity, specificity, PPV, NPV at sensitivity-matched thresholds | `bootstrap_ci_vitaldb_main.csv`, `threshold_metrics_vitaldb_main.csv` |
| Alarm analysis (forward PPV, alarm time) | `forward_ppv.csv`, `alarm_time.csv` |
| ROC and precision-recall curves | `figures/roc_pr_all.png`, `figures/roc_pr_sensitivity_analysis.png` |
| FHR − MAP difference curves with 95% CI | `figures/roc_pr_diff_*.png` |
| Example forecast with conformal prediction interval | `python -m fhr example --caseid 58 --time 9270` → `figures/example_case58_t9270.png` |

## Methods as implemented

### Case selection (`fhr/cohort.py`, `fhr/preprocess.py`)

| Step | Cases | Excluded |
| --- | --- | --- |
| VitalDB cases with an arterial pressure waveform track listed | 3,645 |  |
| Excluded: age < 18 years | 3,605 | 40 |
| Excluded: non-general anesthesia | 3,576 | 29 |
| Adults under general anesthesia | 3,576 |  |
| Excluded: no usable arterial pressure waveform | 3,384 | 192 |
| &nbsp;&nbsp;&nbsp;Listed track not in the recording |  | 188 |
| &nbsp;&nbsp;&nbsp;No artifact-free segment ≥ 90 s |  | 4 |
| **Analysed** | **3,384** |  |

"Listed" means that the track index of VitalDB names an arterial pressure waveform (`ART`) for the case.
"Not in the recording" means that the case's `.vital` file contains no `SNUADC/ART` track.
No case was excluded for failed beat detection.

The status of every candidate case is written to `outputs/cohort.csv`.

**VitalDB client version.** Waveforms are read with `vitaldb` 1.7.2, which loads each case from its
packed `.vital` file (VitalDB open dataset version 1.0.1). This is the data source of the published
analysis. `vitaldb` ≤ 1.6.0 instead reads a per-track CSV interface (deprecated) that returns slightly
different data: waveforms often 1 s longer or shorter, and an arterial waveform for 9 cases whose `.vital`
file has none. With `vitaldb` 1.6.0 the pipeline analyses 3,392 instead of 3,384 cases. Keep the pinned version.

A failed transfer is retried rather than counted as an exclusion. The `vitaldb` client does not raise an
error when a transfer fails; it returns incomplete or empty data. `fhr/preprocess.py` detects this and retries.

No further selection is applied. **The evaluation data are neither balanced nor subsampled**:
every prediction time of every included case is analysed.

### Preprocessing (`fhr/preprocess.py`)

* The arterial waveform is read at 100 Hz. Samples outside 25–200 mmHg are treated as artifact;
  only contiguous artifact-free runs of at least 90 s are kept.
* After a 3-sample (30 ms) moving average, systolic peaks and diastolic valleys are detected beat by beat
  (detection code of Hwang et al., see References).
* Five beat-wise series are linearly interpolated to 1 Hz: heart rate from peak-to-peak intervals,
  heart rate from valley-to-valley intervals, systolic pressure, diastolic pressure and MAP.
  MAP is the mean of the waveform over each beat (valley to valley).

### Predictions (`fhr/scores.py`, `fhr/model.py`)

* A prediction is made every 20 s.
* **FHR**: the model receives the preceding 90 s of the five series and forecasts the next 360 s.
  The FHR score (0–100) is the mean, over the last 60 s of the forecast (5–6 min ahead), of a sigmoid of
  the distance between forecast MAP and 65 mmHg. Windows with missing values receive no score.
* **MAP comparator**: mean MAP of the preceding 20 s.

### Outcome and labels (`fhr/labels.py`)

* **Hypotension**: MAP < 65 mmHg for at least 1 min (three consecutive prediction times).
* **Label** for a prediction window of X min (X = 5, 10, 15): positive if hypotension is present at any
  prediction time between 1 min and X min after the current one.
* **Main analysis**: all prediction times, **including those at which hypotension is already present**.
* **Sensitivity analysis**: prediction times with ongoing hypotension are removed. Labels are assigned
  before the removal.

Event prevalence (proportion of prediction times with a positive label):

| Analysis | Prediction times | 5 min | 10 min | 15 min |
| --- | --- | --- | --- | --- |
| Main analysis | 2,115,265 | 15.1% | 19.5% | 22.7% |
| Ongoing hypotension excluded | 1,907,372 | 7.2% | 11.9% | 15.4% |

Of all prediction times, 9.8% fall within an ongoing hypotensive episode (`outputs/summary.txt`).

Because prevalence differs this much between the two analyses, precision-recall results (AUPRC, PPV)
must be read together with the prevalence of the analysis they come from.

### Performance analysis (`fhr/metrics.py`)

* AUROC and AUPRC of FHR and MAP for each prediction window.
* Sensitivity, specificity, PPV and NPV at MAP < 72, 73 and 74 mmHg, and at the highest FHR threshold
  whose sensitivity is at least that of MAP minus 0.1 percentage points.
* 95% confidence intervals: patient-level (cluster) bootstrap, 1,000 resamples, seed 42.
  FHR and MAP are evaluated on the same resamples, giving the confidence interval of their difference.
* Alarm analysis: an alarm is a threshold crossing (FHR > 23 or MAP < 72) sustained for 1 min.
  As in the code of Mulder et al., FHR alarms are evaluated on the score as computed (no alarm where
  the score is missing) and MAP alarms on the cleaned MAP series.
  The forward analysis classifies each alarm by whether hypotension follows 1 to X min after alarm onset,
  with and without alarms followed by a rapid rise of MAP (suspected intervention).

All settings are in `fhr/config.py`.

## Expected results

Values (95% CI) reported by the authors (`reference_results/bootstrap_ci_vitaldb_main.csv`):

| Analysis | Window | Metric | FHR | MAP | FHR − MAP |
| --- | --- | --- | --- | --- | --- |
| Main analysis | 5 min | AUROC | 0.936 (0.934–0.939) | 0.923 (0.919–0.926) | 0.014 (0.013–0.015) |
| Main analysis | 5 min | AUPRC | 0.803 (0.790–0.815) | 0.777 (0.763–0.790) | 0.026 (0.024–0.028) |
| Main analysis | 10 min | AUROC | 0.892 (0.888–0.896) | 0.875 (0.871–0.880) | 0.017 (0.016–0.018) |
| Main analysis | 10 min | AUPRC | 0.759 (0.745–0.771) | 0.734 (0.720–0.748) | 0.025 (0.023–0.027) |
| Main analysis | 15 min | AUROC | 0.866 (0.861–0.871) | 0.849 (0.844–0.855) | 0.017 (0.016–0.018) |
| Main analysis | 15 min | AUPRC | 0.737 (0.723–0.749) | 0.715 (0.700–0.728) | 0.022 (0.021–0.024) |
| Ongoing hypotension excluded | 5 min | AUROC | 0.871 (0.866–0.875) | 0.839 (0.834–0.843) | 0.032 (0.030–0.034) |
| Ongoing hypotension excluded | 5 min | AUPRC | 0.390 (0.379–0.402) | 0.319 (0.310–0.328) | 0.071 (0.065–0.078) |
| Ongoing hypotension excluded | 10 min | AUROC | 0.818 (0.813–0.823) | 0.788 (0.782–0.793) | 0.030 (0.029–0.032) |
| Ongoing hypotension excluded | 10 min | AUPRC | 0.426 (0.414–0.438) | 0.368 (0.356–0.379) | 0.058 (0.053–0.064) |
| Ongoing hypotension excluded | 15 min | AUROC | 0.795 (0.789–0.801) | 0.768 (0.762–0.774) | 0.027 (0.026–0.029) |
| Ongoing hypotension excluded | 15 min | AUPRC | 0.455 (0.442–0.468) | 0.404 (0.392–0.416) | 0.051 (0.046–0.055) |

Sensitivity-matched thresholds and the corresponding sensitivity, specificity, PPV and NPV are in the same file.

`make compare` (the last step of `make all`) compares your results with this file and reports PASS when
every difference is at most 0.005. Differences in the fifth decimal place are expected; they come from
floating-point arithmetic in model inference, which differs between CPU and GPU.

## Repository contents

| Path | Description |
| --- | --- |
| `fhr/` | Pipeline code (`python -m fhr --help`) |
| `weights/fhr_lstm.pth` | Trained model weights (PyTorch `state_dict`) |
| `weights/conformal_calibration.npz` | Conformal-prediction scaling factors from a held-out calibration set of the development cohort |
| `weights/SHA256SUMS` | Checksums of the two files above |
| `reference_results/` | Results obtained by the authors |
| `tests/` | Unit tests of the model and of the outcome and metric definitions |
| `pyproject.toml`, `uv.lock`, `requirements.txt` | Python environment |

The development data come from a single institution and cannot be shared, so the training code is not
part of this repository. The model definition and the trained weights are complete, so the model can be
applied to any arterial pressure waveform.

## License

Non-commercial use only, see `LICENSE`.

* Code and documentation: CC BY-NC-SA 4.0.
* Model weights (`weights/`): CC BY-NC 4.0. They may not be used commercially;
  any commercial use requires a prior written agreement with Asan Medical Center.

The model is a research tool and is not intended for clinical decision making.

## References

1. Mulder MP, Harmannij-Markusse M, Fresiello L, Donker DW, Potters JW. The Hypotension Prediction Index is
   equally effective in predicting intraoperative hypotension during non-cardiac surgery compared to a mean
   arterial pressure threshold: a prospective observational study. *Anesthesiology* 2024.
   doi: 10.1097/ALN.0000000000004990.
   The outcome definition, the alarm definition and the forward analysis in `fhr/labels.py` are adapted
   from the analysis code of this study, https://github.com/crph-utwente/HPIvalidation (CC BY-NC-SA 4.0).
2. Hwang E, Park YS, Kim JY, Park SH, Kim J, Kim SH. Intraoperative hypotension prediction based on features
   automatically generated within an interpretable deep learning model. *IEEE Trans Neural Netw Learn Syst* 2023.
   doi: 10.1109/TNNLS.2023.3273187.
   The peak and valley detection in `fhr/preprocess.py` uses the code of this study.
3. Lee HC, Park Y, Yoon SB, et al. VitalDB, a high-fidelity multi-parameter vital signs database
   in surgical patients. *Sci Data* 2022;9:279.
   doi: 10.1038/s41597-022-01411-5.
   Source of the data. Use of the data is subject to the VitalDB Data Use Agreement (https://vitaldb.net/dataset/).
