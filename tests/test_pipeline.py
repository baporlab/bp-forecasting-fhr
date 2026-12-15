"""Definitions used in the analysis, checked on small hand-made inputs."""
import numpy as np

from fhr import config as C
from fhr.labels import analyse_case
from fhr.metrics import alarm_fhr, matched_fhr_threshold, metrics
from fhr.preprocess import clean_waveform, valid_runs
from fhr.scores import map_scores, sliding_windows


def test_artifact_handling_keeps_only_long_valid_runs():
    wave = np.full(30_000, 80.0)
    wave[5_000:5_010] = 300.0          # artifact splits the record: 50 s + ~250 s
    out = clean_waveform(wave)
    assert np.isnan(out[:5_010]).all()             # first run is shorter than 90 s -> dropped
    assert valid_runs(out) == [(5_010, 30_000)]


def test_sliding_windows_end_at_the_prediction_time():
    feats = np.arange(200 * 5, dtype=float).reshape(200, 5)
    obs, mp, ends = sliding_windows(feats)
    assert ends == [90, 110, 130, 150, 170, 190]
    assert obs.shape == (6, C.OBS_LEN, 5) and mp.shape == (6, C.MAP_LEN, 5)
    assert (obs[1] == feats[20:110]).all() and (mp[1] == feats[90:110]).all()
    assert np.allclose(map_scores(mp)[1], feats[90:110, -1].mean())


def _case(map_series):
    return analyse_case(np.asarray(map_series, float), np.full(len(map_series), 0.1))


def test_hypotension_needs_one_minute_below_65():
    m = np.full(60, 80.0)
    m[10:12] = 60.0                    # 40 s below 65 -> not an event
    m[30:33] = 60.0                    # 60 s below 65 -> event
    main, filt, patient = _case(m)
    assert patient["hypo_samples"] == 3 and patient["Num_events"] == 1
    assert len(filt["fhr_scores"]) == len(main["fhr_scores"]) - 3     # ongoing hypotension removed


def test_label_window_is_1_to_X_minutes_ahead():
    m = np.full(120, 80.0)
    m[60:63] = 60.0                    # event at rows 60-62 (rows are 20 s apart)
    main, _, _ = _case(m)
    for name, rows in [("label_5min", 15), ("label_10min", 30), ("label_15min", 45)]:
        positive = np.where(main[name] == 1)[0]
        # the event lies 1 min (3 rows) to X min (`rows` rows) after each positive prediction time
        assert positive.min() == 60 - rows and positive.max() == 62 - 3


def test_matched_threshold_reaches_the_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    fhr = np.round(np.clip(rng.normal(30 + 25 * y, 15), 0, 100))
    for target in (0.6, 0.8, 0.9):
        t = matched_fhr_threshold(fhr, y, target)
        assert metrics(y, alarm_fhr(fhr, t))["sensitivity"] >= target
        higher = np.unique(fhr)[np.unique(fhr) > t][0]
        assert metrics(y, alarm_fhr(fhr, higher))["sensitivity"] < target
