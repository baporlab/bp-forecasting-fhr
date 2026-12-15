"""Outcome definition, labels and alarm analysis for one case.

Input: the two score series of a case, one value per prediction time (every 20 s).

    Hypotension (IOH) : MAP < 65 mmHg for at least 3 consecutive rows (1 min)
    Label, X min      : 1 if any IOH row lies between 1 min and X min after the prediction time
    Main analysis     : every prediction time, including those with hypotension already present
    Sensitivity an.   : prediction times with ongoing hypotension (IOH = 1) removed

The cleaning of the two series, the outcome definition, the alarm definition and the forward
analysis are adapted from the analysis code of Mulder et al. (main_analysis.py in
https://github.com/crph-utwente/HPIvalidation, (c) 2024 CRPH group, University of Twente,
CC BY-NC-SA 4.0), with HPI replaced by the FHR score:

    Mulder MP, Harmannij-Markusse M, Fresiello L, Donker DW, Potters JW. The Hypotension
    Prediction Index is equally effective in predicting intraoperative hypotension during
    non-cardiac surgery compared to a mean arterial pressure threshold: a prospective
    observational study. Anesthesiology 2024. doi: 10.1097/ALN.0000000000004990

Changes from that code: input is the 20 s score series of this pipeline, labels are built for
5, 10 and 15 min windows, and the sensitivity analysis without ongoing hypotension is added.
This file is licensed under CC BY-NC-SA 4.0 (see LICENSE).
"""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from . import config as C

pd.set_option('future.no_silent_downcasting', True)


# Suspected intervention = rapid rise of MAP
def condition_5in1(x):     # from MAP < 70: rise of >= 5 mmHg within 20 s (1 row)
    return (x[0] < 70) and ((x[1] - x[0]) >= 5)


def condition_8in6(x):     # from MAP < 70: rise of >= 8 mmHg within 2 min (6 rows)
    return (x[0] < 70) and (max(x) - min(x) >= 8) and (x.argmin() < x.argmax())


def analyse_case(map_values, fhr_values, fhr_thr=C.FHR_ALARM_THRESHOLD, map_thr=C.MAP_ALARM_THRESHOLD):
    """Returns (main, filt, patient): score/label arrays for the main and the sensitivity
    analysis, and a dict of per-patient hypotension and alarm statistics."""
    # 1. One row per prediction time (every 20 s). Column 'FHR' holds the FHR score (0-1).
    data = pd.DataFrame({
        'MAP': np.asarray(map_values).flatten(),
        'FHR': np.asarray(fhr_values).flatten()
    })
    data = data[data['FHR'] != -1]

    # 2. Keep the span in which both MAP and the score are available
    map_start, map_end = data['MAP'].first_valid_index(), data['MAP'].last_valid_index()
    fhr_start, fhr_end = data['FHR'].first_valid_index(), data['FHR'].last_valid_index()
    if map_start is not None and fhr_start is not None:
        data = data.loc[max(map_start, fhr_start):min(map_end, fhr_end)].reset_index(drop=True)

    # Alarm input for FHR: the score as computed (x100, rounded), not interpolated, as in Mulder et al.
    data['FHR_alarm_src'] = (data['FHR'] * 100).round()
    data['MAP_clean'] = data['MAP'].astype(np.float64)
    data['FHR_clean'] = data['FHR'].astype(np.float64)

    # 3. Remove isolated MAP spikes (drop >= 30 mmHg immediately followed by rise >= 30 mmHg) and interpolate
    mask = (data['MAP_clean'].diff() <= -30) & (data['MAP_clean'].diff().shift(-1) >= 30)
    data.loc[mask, ['MAP_clean', 'FHR_clean']] = np.nan
    data['MAP_clean'] = data['MAP_clean'].interpolate(method='linear')
    data['FHR_clean'] = data['FHR_clean'].interpolate(method='linear')
    data['FHR_clean'] = data['FHR_clean'] * 100
    data['MAP_clean'] = data['MAP_clean'].round()
    data['FHR_clean'] = data['FHR_clean'].round()

    # 4. IOH: MAP < 65 mmHg for at least 3 consecutive rows (1 min)
    data['IOH'] = 0
    for j in range(len(data) - 2):
        if data.loc[j, 'MAP_clean'] < C.IOH_THRESHOLD and data.loc[j + 1, 'MAP_clean'] < C.IOH_THRESHOLD and data.loc[j + 2, 'MAP_clean'] < C.IOH_THRESHOLD:
            data.loc[j, 'IOH'] = 1
            data.loc[j + 1, 'IOH'] = 1
            data.loc[j + 2, 'IOH'] = 1

    # 5. Alarm: threshold crossed for 3 consecutive rows (1 min)
    #    FHR alarms use the score as computed, MAP alarms use the cleaned MAP (as in Mulder et al.)
    data['FHR_alarm'] = 0
    data['MAP_alarm'] = 0
    for j in range(len(data) - 2):
        if data.loc[j, 'FHR_alarm_src'] > fhr_thr and data.loc[j + 1, 'FHR_alarm_src'] > fhr_thr and data.loc[j + 2, 'FHR_alarm_src'] > fhr_thr:
            data.loc[j, 'FHR_alarm'] = 1
            data.loc[j + 1, 'FHR_alarm'] = 1
            data.loc[j + 2, 'FHR_alarm'] = 1
    for j in range(len(data) - 2):
        if data.loc[j, 'MAP_clean'] < map_thr and data.loc[j + 1, 'MAP_clean'] < map_thr and data.loc[j + 2, 'MAP_clean'] < map_thr:
            data.loc[j, 'MAP_alarm'] = 1
            data.loc[j + 1, 'MAP_alarm'] = 1
            data.loc[j + 2, 'MAP_alarm'] = 1

    fhr_samples = sum(data['FHR_alarm'])
    alarming_fhr = data['FHR_alarm'].eq(1)
    fhr_alarms = (alarming_fhr & ~alarming_fhr.shift(fill_value=False)).cumsum()
    map_samples = sum(data['MAP_alarm'])
    alarming_map = data['MAP_alarm'].eq(1)
    map_alarms = (alarming_map & ~alarming_map.shift(fill_value=False)).cumsum()

    # 6. Labels: IOH present 1–5 / 1–10 / 1–15 min after the prediction time (computed on the full series)
    data['5min_prediction'] = 0
    data['10min_prediction'] = 0
    data['15min_prediction'] = 0
    mask = data['IOH'].rolling(window=13, min_periods=3).sum().gt(0).shift(-15).fillna(False)
    data.loc[mask, '5min_prediction'] = 1
    mask = data['IOH'].rolling(window=28, min_periods=3).sum().gt(0).shift(-30).fillna(False)
    data.loc[mask, '10min_prediction'] = 1
    mask = data['IOH'].rolling(window=43, min_periods=3).sum().gt(0).shift(-45).fillna(False)
    data.loc[mask, '15min_prediction'] = 1

    # Main analysis: every prediction time
    main = {
        'fhr_scores':   data['FHR_clean'].values.copy(),
        'map_scores':  -data['MAP_clean'].values.copy(),
        'label_5min':   data['5min_prediction'].values.copy(),
        'label_10min':  data['10min_prediction'].values.copy(),
        'label_15min':  data['15min_prediction'].values.copy(),
    }
    # Sensitivity analysis: rows with ongoing hypotension removed (labels were computed above)
    keep = data['IOH'].values == 0
    filt = {
        'fhr_scores':   data['FHR_clean'].values[keep].copy(),
        'map_scores':  -data['MAP_clean'].values[keep].copy(),
        'label_5min':   data['5min_prediction'].values[keep].copy(),
        'label_10min':  data['10min_prediction'].values[keep].copy(),
        'label_15min':  data['15min_prediction'].values[keep].copy(),
    }

    # 7. Hypotension burden
    minutes_data = len(data) / 3
    hypo_samples = data['IOH'].sum()
    hypotension = data['IOH'].eq(1)
    hypo_events = (hypotension & ~hypotension.shift(fill_value=False)).cumsum()

    aut_vector = data.groupby(hypo_events).apply(
        lambda x: trapezoid(-x.loc[x['IOH'] == 1, 'MAP_clean'].values + 65, dx=1/3))
    event_lengths = data.groupby(hypo_events).apply(
        lambda x: len(x[x['IOH'] == 1]) / 3 if x['IOH'].sum() > 0 else np.nan).dropna()

    patient = {
        'n_points': len(data),
        'hypo_samples': hypo_samples,
        'n_events_total': hypo_events.max(),

        'Monitoring_time_min': minutes_data,
        'Hypotension_present': hypo_samples > 0,
        'Hypotension_duration_min': hypo_samples / 3,
        'Proportion_surgery_%': (hypo_samples / 3) / minutes_data * 100,
        'Num_events': len(event_lengths),
        'Event_length_median': event_lengths.median(),
        'AUT': aut_vector.sum(),
        'TWA': aut_vector.sum() / minutes_data,

        'MAP alarm samples': map_samples,
        'MAP alarm present': map_samples > 0,
        'MAP alarm duration (minutes)': map_samples / 3,
        'MAP alarm duration (%)': map_samples / len(data) * 100,
        'Number of MAP alarms': max(map_alarms),

        'FHR alarm samples': fhr_samples,
        'FHR alarm present': fhr_samples > 0,
        'FHR alarm duration (minutes)': fhr_samples / 3,
        'FHR alarm duration (%)': fhr_samples / len(data) * 100,
        'Number of FHR alarms': max(fhr_alarms),
    }

    # 8. Forward analysis (as in Mulder et al.): window from 1 min to X min after alarm onset,
    #    truncated at the next alarm onset
    data['condition_5in1'] = data.MAP_clean.rolling(2).apply(condition_5in1, raw=True)
    data['condition_8in6'] = data.MAP_clean.rolling(6).apply(condition_8in6, raw=True)
    episodes = {'FHR': (data.groupby(fhr_alarms), 'FHR_alarm'),
                'MAP': (data.groupby(map_alarms), 'MAP_alarm')}

    for minutes in [5, 10, 15]:
        window_size = minutes * 3
        for nm, (eps, acol) in episodes.items():
            tp_u, fp_u, tp_c, fp_c, excl = 0, 0, 0, 0, 0
            for episode_number, group in eps:
                if episode_number == 0:                   # before the first alarm
                    continue
                prediction_window = group[3:window_size + 1]
                if prediction_window['IOH'].sum():
                    tp_u += 1; tp_c += 1
                else:
                    fp_u += 1
                    if prediction_window['condition_5in1'].sum() == 0 and prediction_window['condition_8in6'].sum() == 0:
                        fp_c += 1                         # no intervention -> FP
                    else:
                        excl += int(group[acol].sum())    # intervention -> excluded (number of alarm rows recorded)
            patient[f'win{minutes}_{nm}_alarm_uncorrected_tp'] = tp_u
            patient[f'win{minutes}_{nm}_alarm_uncorrected_fp'] = fp_u
            patient[f'win{minutes}_{nm}_alarm_corrected_tp'] = tp_c
            patient[f'win{minutes}_{nm}_alarm_corrected_fp'] = fp_c
            patient[f'win{minutes}_{nm}_alarm_excl_samples'] = excl

    return main, filt, patient
