"""Stage 2: arterial waveform -> beat-to-beat features at 1 Hz.

For every case: download the 100 Hz waveform, remove artifact, detect beats and derive five
series sampled once per second:

    [heart rate (peak-to-peak), heart rate (valley-to-valley), systolic, diastolic, mean pressure]

The result of each case is cached in ``data/features/<caseid>.npy`` so that the stage can be
interrupted and resumed.

The peak and valley detection (``peak_valley``) uses the code of an earlier study from the same group:

    Hwang E, Park YS, Kim JY, Park SH, Kim J, Kim SH. Intraoperative hypotension prediction based
    on features automatically generated within an interpretable deep learning model.
    IEEE Trans Neural Netw Learn Syst 2023. doi: 10.1109/TNNLS.2023.3273187
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import vitaldb
from joblib import Parallel, delayed
from tqdm import tqdm

from . import config as C

EXCL_NO_TRACK = "no ART waveform track in the case's .vital file"
EXCL_NO_SEGMENT = "no artifact-free run >= 90 s"
EXCL_NO_BEATS = "no beats detected"


# ── Download ─────────────────────────────────────────────────────────────
# vitaldb >= 1.6.1 reads each case from its packed .vital file (open dataset version
# vitaldb.dataset.DATASET_VERSION). A failed transfer does not raise: the library prints
# "Error in reading file" and returns whatever it has read, or all-NaN if the track was not
# reached. Both cases are detected here and retried, so that a network problem can never be
# counted as an excluded case.
def _vital_track_names(caseid):
    from vitaldb.dataset import DATASET_VERSION, api_url
    from vitaldb.utils import VitalFile
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        vf = VitalFile(f"{api_url}/{DATASET_VERSION}/{caseid}.vital", header_only=True)
    if "Error in reading file" in out.getvalue():
        raise RuntimeError(out.getvalue().strip())
    return vf.get_track_names()


def load_waveform(caseid, n_retry=5):
    """Arterial pressure waveform at 100 Hz, or None if the case's .vital file has no ART track.

    Raises if the download keeps failing.
    """
    last = None
    for _ in range(n_retry):
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                data = vitaldb.load_case(caseid, ["ART"], 1 / C.FS).flatten()
            if "Error in reading file" in out.getvalue():
                raise RuntimeError(out.getvalue().strip())
            if len(data) == 0:
                raise RuntimeError("empty download")
            if np.isnan(data).all():
                tracks = _vital_track_names(caseid)
                if not tracks:          # header could not be read: treat as a failed transfer
                    raise RuntimeError("no tracks in header")
                if not any(t.split("/")[-1] == "ART" for t in tracks):
                    return None         # genuinely no ART waveform in this case's .vital file
            return data
        except Exception as e:      # noqa: BLE001
            last = e
    raise RuntimeError(f"case {caseid}: download failed ({last})")


# ── Artifact handling ────────────────────────────────────────────────────
def valid_runs(values):
    """(start, end) of every contiguous run of non-NaN samples."""
    valid = ~np.isnan(values)
    edges = np.diff(np.r_[0, valid.astype(np.int8), 0])
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def clean_waveform(data):
    """Keep only runs of >= 90 s with all samples in [25, 200) mmHg; everything else becomes NaN."""
    valid_mask = (data >= C.MIN_VALID) & (data < C.MAX_VALID)
    data = np.where(valid_mask, data, np.nan)

    new_data = np.full_like(data, np.nan, dtype=float)
    for s, e in valid_runs(data):
        if (e - s) >= C.MIN_RUN:
            new_data[s:e] = data[s:e]
    return new_data


def smooth(data, win_size=C.SMOOTH_WIN):
    """Trailing moving average (pandas rolling mean, min_periods=1)."""
    smoothed = pd.Series(data.flatten()).rolling(window=win_size, min_periods=1).mean()
    return smoothed.to_numpy(dtype=np.float32)


# ── Beat detection ───────────────────────────────────────────────────────
def peak_valley(DetectData):
    """Systolic peaks and diastolic valleys of one smoothed waveform segment (1-D array)."""
    DetectData_2d = DetectData.reshape(-1, 1)

    GradSignal = np.gradient(DetectData_2d[:, 0])
    NegGradIDX = np.where(GradSignal < 0)[0]
    NegGradIDX = np.delete(NegGradIDX, np.where(NegGradIDX == 0))
    CandidatePeakIDX = NegGradIDX[GradSignal[NegGradIDX - 1] >= 0]

    for _ in range(3):
        DiffBtwPeak = DetectData_2d[CandidatePeakIDX][1:] - DetectData_2d[CandidatePeakIDX][:-1]
        ConditionSmaller = np.where(DiffBtwPeak < -20)[0] + 1
        ConditionGreater = np.where(DiffBtwPeak > 20)[0]
        DeletCondition = np.unique(np.concatenate([ConditionSmaller, ConditionGreater]))
        CandidatePeakIDX = np.delete(CandidatePeakIDX, DeletCondition)

    SelectedPeakIDX = CandidatePeakIDX[np.where(DetectData_2d[CandidatePeakIDX] > 60)[0]].copy() - 1

    if SelectedPeakIDX.shape[0] != 0:
        PeakIntervalDiff = SelectedPeakIDX[1:] - SelectedPeakIDX[:-1]
        PrevIDX = SelectedPeakIDX[np.where(PeakIntervalDiff < 48)[0]]
        BehindIDX = SelectedPeakIDX[np.where(PeakIntervalDiff < 48)[0] + 1]

        BehindBig = np.where(DetectData_2d[BehindIDX] - DetectData_2d[PrevIDX] < 0)[0]
        PrevBig = np.where(DetectData_2d[BehindIDX] - DetectData_2d[PrevIDX] >= 0)[0]
        DeletCondition = np.unique(np.concatenate([BehindIDX[BehindBig], PrevIDX[PrevBig]]))

        SelectedPeakIDX = np.array([i for i in SelectedPeakIDX if i not in DeletCondition])
        SelectedPeakIDX = np.unique(SelectedPeakIDX[SelectedPeakIDX >= 0])

        SelectedValleyIDX = []
        if len(SelectedPeakIDX) >= 2:
            P2PIDX = np.concatenate([SelectedPeakIDX[:-1][..., np.newaxis], SelectedPeakIDX[1:][..., np.newaxis]], axis=-1)
            SelectedValleyIDX = [np.argmin(DetectData_2d[i[0]:i[1]]) + i[0] for i in P2PIDX]

        if SelectedPeakIDX[0] > 20:
            SelectedValleyIDX = np.concatenate([[np.argmin(DetectData_2d[0:SelectedPeakIDX[0]])], SelectedValleyIDX])
        if (DetectData_2d.shape[0] - SelectedPeakIDX[-1]) > 20:
            if len(SelectedValleyIDX) > 0:
                last_valley = SelectedValleyIDX[-1]
            else:
                last_valley = SelectedPeakIDX[-1]
            SelectedValleyIDX = np.concatenate([SelectedValleyIDX, [last_valley + np.argmin(DetectData_2d[SelectedPeakIDX[-1]:])]])

        if len(SelectedValleyIDX) > 0 and SelectedPeakIDX[0] == SelectedValleyIDX[0]:
            if SelectedPeakIDX[0] > 60:
                SelectedPeakIDX = SelectedPeakIDX[1:]
            else:
                SelectedValleyIDX = SelectedValleyIDX[1:]

        return np.array(SelectedPeakIDX, dtype=int), np.array(SelectedValleyIDX, dtype=int)

    else:
        return np.array([], dtype=int), np.array([], dtype=int)


def detect_beats(smoothed_wave):
    """Peak and valley sample indices of a whole case (absolute indices)."""
    peak_indices_total = []
    valley_indices_total = []

    for seg_start, seg_end in valid_runs(smoothed_wave):
        segment_wave = smoothed_wave[seg_start:seg_end]
        peaks, valleys = peak_valley(segment_wave)

        # Drop the first and last detected beat of each segment (edge effects)
        if len(peaks) > 2:
            peaks = peaks[1:-1]
        else:
            peaks = np.array([], dtype=int)

        if len(valleys) > 2:
            valleys = valleys[1:-1]
        else:
            valleys = np.array([], dtype=int)

        if len(peaks) > 0:
            peak_indices_total.extend((peaks + seg_start).tolist())
        if len(valleys) > 0:
            valley_indices_total.extend((valleys + seg_start).tolist())

    return np.array(peak_indices_total, dtype=int), np.array(valley_indices_total, dtype=int)


# ── Beat-to-beat features at 1 Hz ────────────────────────────────────────
def _interpolate(aligned_start, aligned_end, index_array, value_array, downsample):
    """Linear interpolation of beat-wise values, evaluated at the 1 Hz grid points."""
    if len(index_array) < 2:
        return np.array([])
    xs = np.arange(aligned_start, aligned_end, downsample)
    return np.interp(xs, index_array, np.asarray(value_array, dtype=np.float64).ravel())


def beat_features(smoothed_wave, peak_idx, valley_idx, downsample=C.FS):
    """1 Hz series of one case, shape (T, 5): [HR peak-to-peak, HR valley-to-valley, SBP, DBP, MAP]."""
    segment_data = np.asarray(smoothed_wave, dtype=np.float64)
    abs_peak_idx = np.asarray(peak_idx, dtype=np.int64)
    abs_valley_idx = np.asarray(valley_idx, dtype=np.int64)

    total_len_down = len(segment_data) // downsample

    peak_signal_full = np.full(total_len_down, np.nan)
    valley_signal_full = np.full(total_len_down, np.nan)
    peak_interval_full = np.full(total_len_down, np.nan)
    valley_interval_full = np.full(total_len_down, np.nan)
    mean_signal_full = np.full(total_len_down, np.nan)

    for seg_start, seg_end in valid_runs(segment_data):
        aligned_start = ((seg_start // downsample) + 1) * downsample
        aligned_end = (seg_end // downsample) * downsample
        if aligned_start >= aligned_end:
            continue

        seg_peak_idx = abs_peak_idx[(abs_peak_idx >= seg_start) & (abs_peak_idx < seg_end)]
        seg_valley_idx = abs_valley_idx[(abs_valley_idx >= seg_start) & (abs_valley_idx < seg_end)]
        if len(seg_peak_idx) < 2 or len(seg_valley_idx) < 2:
            continue

        # Heart rate (bpm) from beat-to-beat intervals, stored at the later beat
        peak_hr = 6000 / np.diff(seg_peak_idx)
        valley_hr = 6000 / np.diff(seg_valley_idx)

        # Beat MAP: mean of the waveform from one valley to the next, stored at the valley that ends the beat
        cs = np.r_[0.0, np.cumsum(segment_data[seg_start:seg_end])]
        v = seg_valley_idx - seg_start
        beat_map = (cs[v[1:]] - cs[v[:-1]]) / (v[1:] - v[:-1])

        peak_signal = _interpolate(aligned_start, aligned_end, seg_peak_idx, segment_data[seg_peak_idx], downsample)
        valley_signal = _interpolate(aligned_start, aligned_end, seg_valley_idx, segment_data[seg_valley_idx], downsample)
        peak_interval = _interpolate(aligned_start, aligned_end, seg_peak_idx[1:], peak_hr, downsample)
        valley_interval = _interpolate(aligned_start, aligned_end, seg_valley_idx[1:], valley_hr, downsample)
        mean_signal = _interpolate(aligned_start, aligned_end, seg_valley_idx[1:], beat_map, downsample)

        min_len = min(len(peak_signal), len(valley_signal), len(peak_interval),
                      len(valley_interval), len(mean_signal))
        if min_len == 0:
            continue

        ds_start = aligned_start // downsample
        ds_end = ds_start + min_len
        peak_signal_full[ds_start:ds_end] = peak_signal[:min_len]
        valley_signal_full[ds_start:ds_end] = valley_signal[:min_len]
        peak_interval_full[ds_start:ds_end] = peak_interval[:min_len]
        valley_interval_full[ds_start:ds_end] = valley_interval[:min_len]
        mean_signal_full[ds_start:ds_end] = mean_signal[:min_len]

    return np.stack([peak_interval_full, valley_interval_full,
                     peak_signal_full, valley_signal_full, mean_signal_full], axis=-1)


# ── One case, all cases ──────────────────────────────────────────────────
def waveform_to_features(raw):
    """Full preprocessing of one raw waveform. Returns (features or None, status)."""
    smoothed = smooth(clean_waveform(raw))
    if np.isnan(smoothed).all():
        return None, EXCL_NO_SEGMENT
    peaks, valleys = detect_beats(smoothed)
    if len(peaks) == 0 or len(valleys) == 0:
        return None, EXCL_NO_BEATS
    return beat_features(smoothed, peaks, valleys), "included"


def process_case(caseid):
    """Download and preprocess one case; cached on disk. Returns (caseid, status, seconds)."""
    f_feat = C.FEATURE_DIR / f"{caseid}.npy"
    f_excl = C.FEATURE_DIR / f"{caseid}.excluded"
    if f_feat.exists():
        return caseid, "included", len(np.load(f_feat))
    if f_excl.exists():
        return caseid, f_excl.read_text(), 0

    raw = load_waveform(caseid)
    if raw is None:
        features, status = None, EXCL_NO_TRACK
    else:
        features, status = waveform_to_features(raw)
    if features is None:
        f_excl.write_text(status)
        return caseid, status, 0
    tmp = C.FEATURE_DIR / f"{caseid}.tmp.npy"
    np.save(tmp, features)
    tmp.rename(f_feat)
    return caseid, status, len(features)


def run(caseids, n_jobs=8):
    C.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = Parallel(n_jobs=n_jobs)(delayed(process_case)(c) for c in tqdm(caseids, desc="preprocess"))
    manifest = pd.DataFrame(rows, columns=["caseid", "status", "seconds"])
    manifest.to_csv(C.OUT_DIR / "cohort.csv", index=False)
    print(manifest["status"].value_counts().to_string())
    return manifest


def included_caseids():
    """Case IDs of the analysed cohort, in analysis order."""
    manifest = pd.read_csv(C.OUT_DIR / "cohort.csv")
    return manifest.loc[manifest["status"] == "included", "caseid"].tolist()
