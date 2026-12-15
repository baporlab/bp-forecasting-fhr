"""Discrimination, sensitivity-matched thresholds and patient-level bootstrap confidence intervals.

Scores are oriented so that a higher value means a higher risk:
    fhr_scores = FHR score (0–100)          alarm rule: FHR > t
    map_scores = −MAP (mmHg)                alarm rule: map_score > −72  <=>  MAP < 72
"""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from . import config as C

KEYS = {'FHR': 'fhr_scores', 'MAP': 'map_scores'}
WINDOWS = C.WINDOWS
threshold_map = {w: C.MAP_THRESHOLDS for w in WINDOWS}
TOL = C.TOL
N_BOOT = C.N_BOOT
SEED = C.SEED


def apply_valid_mask_per_case(case_list):
    """Keep the time points at which both scores and all labels are available, so that
    FHR and MAP are always compared on exactly the same time points."""
    cleaned = []
    for c in case_list:
        fhr = np.array(c['fhr_scores'], dtype=np.float64)
        mp = np.array(c['map_scores'], dtype=np.float64)
        l5 = np.array(c['label_5min'], dtype=np.float64)
        l10 = np.array(c['label_10min'], dtype=np.float64)
        l15 = np.array(c['label_15min'], dtype=np.float64)

        mask = (~np.isnan(fhr) & ~np.isnan(mp)
                & ~np.isnan(l5) & ~np.isnan(l10) & ~np.isnan(l15))

        cleaned.append({
            'fhr_scores':  fhr[mask],
            'map_scores':  mp[mask],
            'label_5min':  l5[mask].astype(int),
            'label_10min': l10[mask].astype(int),
            'label_15min': l15[mask].astype(int),
        })
    return cleaned


def pool(case_list, key):
    return np.concatenate([np.asarray(c[key], dtype=float) for c in case_list])


def alarm_map(s, thr):          # map_score = −MAP, so 'MAP < 72' <=> map_score > −72
    return s > thr


def alarm_fhr(s, thr):          # FHR > t
    return s > thr


def metrics(y, alarm):
    tp = int(np.sum(alarm & (y == 1))); fn = int(np.sum(~alarm & (y == 1)))
    fp = int(np.sum(alarm & (y == 0))); tn = int(np.sum(~alarm & (y == 0)))
    div = lambda a, b: a / b if b else np.nan
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                sensitivity=div(tp, tp + fn), specificity=div(tn, tn + fp),
                PPV=div(tp, tp + fp), NPV=div(tn, tn + fn))


def matched_fhr_threshold(fhr, y, target_sens):
    """Highest t for which the rule FHR > t has sensitivity >= target_sens."""
    pos = np.sort(fhr[y == 1])[::-1]
    k = int(np.ceil(target_sens * len(pos) - 1e-12))
    k = min(max(k, 1), len(pos))
    s_k = pos[k - 1]
    vals = np.unique(fhr)
    below = vals[vals < s_k]
    return below[-1] if len(below) else -np.inf


def define_thresholds(case_list):
    """For one analysis set: the FHR threshold whose sensitivity matches each MAP threshold."""
    fhr_, map_ = pool(case_list, KEYS['FHR']), pool(case_list, KEYS['MAP'])
    out = []
    for w in WINDOWS:
        y = pool(case_list, f'label_{w}').astype(int)
        for mt in threshold_map[w]:
            sens_map = metrics(y, alarm_map(map_, mt))['sensitivity']
            ft = matched_fhr_threshold(fhr_, y, sens_map - TOL)
            sens_fhr = metrics(y, alarm_fhr(fhr_, ft))['sensitivity']
            out.append(dict(window=w, MAP_threshold=mt, MAP_sens=sens_map,
                            FHR_threshold=ft, FHR_sens=sens_fhr, diff=sens_fhr - sens_map))
    return out


def run_threshold_analysis(sets, out_csv):
    """Determine thresholds per set -> confusion matrices. Returns (thr_tables, res)."""
    thr_tables = {name: define_thresholds(cl) for name, cl in sets.items()}
    for name, tbl in thr_tables.items():
        df = pd.DataFrame(tbl)
        print(f'\n[threshold: {name}, rule FHR > t, tolerance {TOL * 100:.1f} %p]')
        print(df.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        bad = df[df['diff'] < -TOL - 1e-12]
        print('Rows outside the tolerance:', 'none' if bad.empty else f'\n{bad}')

    rows = []
    for set_name, case_list in sets.items():
        fhr, mp = pool(case_list, KEYS['FHR']), pool(case_list, KEYS['MAP'])
        for r in thr_tables[set_name]:
            y = pool(case_list, f"label_{r['window']}").astype(int)
            for method, alarm, thr in [('MAP', alarm_map(mp, r['MAP_threshold']), r['MAP_threshold']),
                                       ('FHR', alarm_fhr(fhr, r['FHR_threshold']), r['FHR_threshold'])]:
                rows.append(dict(set=set_name, window=r['window'], MAP_threshold=r['MAP_threshold'],
                                 method=method, threshold=thr, n=len(y), prevalence=y.mean(),
                                 **metrics(y, alarm)))
    res = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print('\n' + res.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    res.to_csv(out_csv, index=False)
    print(f'saved: {C.rel(out_csv)}')
    return thr_tables, res


# ── Patient-level bootstrap ──────────────────────────────────────────────
#   - Estimate: point estimate on the full data / CI: 2.5th and 97.5th percentiles over patient-level resamples
#   - FHR and MAP use the same resamples (paired -> CI of the difference as well)
#   - Thresholds are fixed at the values determined on the full data of each set
def patient_histograms(case_list, score_key, label_key):
    """Per-patient counts of positives / negatives at each score value (patients x score values),
    scores in descending order."""
    vals = np.unique(np.concatenate([np.asarray(c[score_key], float) for c in case_list]))[::-1]
    if len(vals) > 20000:
        print(f'  ⚠ {score_key}: {len(vals):,} distinct score values -> high memory use')
    pos = np.zeros((len(case_list), len(vals))); neg = np.zeros((len(case_list), len(vals)))
    for i, c in enumerate(case_list):
        s = np.asarray(c[score_key], float); y = np.asarray(c[label_key]).astype(bool)
        idx = len(vals) - 1 - np.searchsorted(vals[::-1], s)
        pos[i] = np.bincount(idx[y], minlength=len(vals)); neg[i] = np.bincount(idx[~y], minlength=len(vals))
    return pos, neg


def auc_from_counts(p, n):
    tp, fp = np.cumsum(p), np.cumsum(n)
    if tp[-1] == 0 or fp[-1] == 0:
        return np.nan, np.nan
    tpr = np.r_[0, tp / tp[-1]]; fpr = np.r_[0, fp / fp[-1]]
    prec = np.r_[1, tp / np.maximum(tp + fp, 1)]
    return trapezoid(tpr, fpr), trapezoid(prec, tpr)


def case_confusion(case_list, key, label_key, alarm_fn, thr):
    out = np.zeros((len(case_list), 4))
    for i, c in enumerate(case_list):
        s = np.asarray(c[key], float); y = np.asarray(c[label_key]).astype(int)
        a = alarm_fn(s, thr)
        out[i] = [np.sum(a & (y == 1)), np.sum(a & (y == 0)), np.sum(~a & (y == 1)), np.sum(~a & (y == 0))]
    return out


def rates(c):
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), PPV=tp / (tp + fp), NPV=tn / (tn + fn))


ci = lambda a: np.nanpercentile(a, [2.5, 97.5])


def run_bootstrap(sets, thr_tables, out_csv):
    """AUROC / AUPRC and matched-threshold metrics per set: point estimates + bootstrap CIs."""
    rows = []
    for s_idx, (set_name, case_list) in enumerate(sets.items()):
        n_case = len(case_list)
        rng = np.random.default_rng(SEED + s_idx)
        W = np.stack([np.bincount(rng.integers(0, n_case, n_case), minlength=n_case) for _ in range(N_BOOT)])
        print(f'[{set_name}] cases {n_case:,} | {N_BOOT} bootstrap resamples')

        for w in WINDOWS:
            lk = f'label_{w}'
            est, boot = {}, {}
            for method in ['FHR', 'MAP']:
                pos, neg = patient_histograms(case_list, KEYS[method], lk)
                est[method] = auc_from_counts(pos.sum(0), neg.sum(0))
                boot[method] = np.array([auc_from_counts(wb @ pos, wb @ neg) for wb in W])
            for j, m in enumerate(['AUROC', 'AUPRC']):
                for method in ['FHR', 'MAP']:
                    lo, hi = ci(boot[method][:, j])
                    rows.append(dict(set=set_name, window=w, MAP_threshold='', FHR_threshold='', metric=m,
                                     method=method, estimate=est[method][j], lo=lo, hi=hi))
                lo, hi = ci(boot['FHR'][:, j] - boot['MAP'][:, j])
                rows.append(dict(set=set_name, window=w, MAP_threshold='', FHR_threshold='', metric=m,
                                 method='FHR − MAP', estimate=est['FHR'][j] - est['MAP'][j], lo=lo, hi=hi))

            for r in [r for r in thr_tables[set_name] if r['window'] == w]:
                cc = {'MAP': case_confusion(case_list, KEYS['MAP'], lk, alarm_map, r['MAP_threshold']),
                      'FHR': case_confusion(case_list, KEYS['FHR'], lk, alarm_fhr, r['FHR_threshold'])}
                e = {k: rates(v.sum(0)) for k, v in cc.items()}      # point estimate
                b = {k: rates(W @ v) for k, v in cc.items()}         # per resample
                for m in ['sensitivity', 'specificity', 'PPV', 'NPV']:
                    for method in ['FHR', 'MAP']:
                        lo, hi = ci(b[method][m])
                        rows.append(dict(set=set_name, window=w, MAP_threshold=r['MAP_threshold'],
                                         FHR_threshold=r['FHR_threshold'], metric=m, method=method,
                                         estimate=e[method][m], lo=lo, hi=hi))
                    lo, hi = ci(b['FHR'][m] - b['MAP'][m])
                    rows.append(dict(set=set_name, window=w, MAP_threshold=r['MAP_threshold'],
                                     FHR_threshold=r['FHR_threshold'], metric=m, method='FHR − MAP',
                                     estimate=e['FHR'][m] - e['MAP'][m], lo=lo, hi=hi))

    ci_df = pd.DataFrame(rows)
    ci_df['threshold'] = ci_df.apply(
        lambda d: f"MAP < {-d.MAP_threshold:.0f} | FHR > {d.FHR_threshold:.0f}" if d.MAP_threshold != '' else '',
        axis=1)
    ci_df['value (95% CI)'] = ci_df.apply(lambda d: f"{d.estimate:.3f} ({d.lo:.3f}–{d.hi:.3f})", axis=1)

    pd.set_option('display.width', 250)
    for set_name in sets:
        print(f'\n===== {set_name} =====')
        t = ci_df[ci_df.set == set_name].pivot_table(index=['window', 'threshold', 'metric'], columns='method',
                                                     values='value (95% CI)', aggfunc='first', sort=False)
        print(t[['FHR', 'MAP', 'FHR − MAP']].to_string())
    ci_df.to_csv(out_csv, index=False)
    print(f'\nsaved: {C.rel(out_csv)}')
    return ci_df


# ── Hypotension burden and alarm tables ──────────────────────────────────
def _miqr(s, nd=1):
    s = s.dropna()
    if len(s) == 0:
        return '-'
    q = s.quantile([0.25, 0.5, 0.75]).values
    return f"{q[1]:.{nd}f} [{q[0]:.{nd}f}, {q[2]:.{nd}f}]"


def print_burden(d):
    print(f"Monitoring time: {d['Monitoring_time_min'].mean():.1f} ± {d['Monitoring_time_min'].std():.1f}")
    print(f"Incidence: {d['Hypotension_present'].mean() * 100:.0f}%")
    print(f"Total duration: {_miqr(d['Hypotension_duration_min'])}")
    print(f"Proportion of surgery time: {_miqr(d['Proportion_surgery_%'])}")
    print(f"Number of events: {_miqr(d['Num_events'], 0)}")
    print(f"Length of events: {_miqr(d['Event_length_median'])}")
    print(f"AUT: {_miqr(d['AUT'])} mmHg·min")
    print(f"TWA: {_miqr(d['TWA'], 2)} mmHg")
    for nm in ['MAP', 'FHR']:
        print(f"[{nm} alarm]")
        print(f"  Patients with alarm: {d[f'{nm} alarm present'].sum()} ({d[f'{nm} alarm present'].mean() * 100:.0f}%)")
        print(f"  Alarm duration: {_miqr(d[f'{nm} alarm duration (minutes)'])} min")
        print(f"  Alarm proportion: {_miqr(d[f'{nm} alarm duration (%)'])} %")
        print(f"  Number of alarms: {_miqr(d[f'Number of {nm} alarms'], 0)}")


def forward_ppv_table(d, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))          # patient-level cluster bootstrap
    rows = []
    for m in [5, 10, 15]:
        row = {'Prediction window': f'1–{m} min'}
        for tag, lab in [('uncorrected', 'All alarms'), ('corrected', 'Excl. interventions')]:
            for nm in ['FHR', 'MAP']:
                tp = d[f'win{m}_{nm}_alarm_{tag}_tp'].to_numpy(float)
                fp = d[f'win{m}_{nm}_alarm_{tag}_fp'].to_numpy(float)
                ppv = tp.sum() / (tp.sum() + fp.sum()) * 100
                btp, bfp = tp[idx].sum(1), fp[idx].sum(1)
                with np.errstate(invalid='ignore'):
                    bppv = btp / (btp + bfp) * 100
                lo, hi = np.nanpercentile(bppv, [2.5, 97.5])
                row[f'{lab} | PPV {nm} % (95% CI)'] = f"{ppv:.1f} ({lo:.1f}–{hi:.1f})"
                row[f'{lab} | {nm} TP/FP'] = f"{int(tp.sum())}/{int(fp.sum())}"
        rows.append(row)
    return pd.DataFrame(rows).set_index('Prediction window')


def alarm_time_table(d, n_boot=1000, seed=42):
    """Total alarm time: all alarms / excluding suspected interventions."""
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))                     # patient-level cluster bootstrap
    mon = (d['Monitoring_time_min'] * 3).to_numpy(float)           # number of time points per patient
    mon_b = mon[idx].sum(1)

    def fmt(samples):
        s_b = samples[idx].sum(1)
        mins, pct = samples.sum() / 3, samples.sum() / mon.sum() * 100
        m_lo, m_hi = np.percentile(s_b / 3, [2.5, 97.5])
        p_lo, p_hi = np.percentile(s_b / mon_b * 100, [2.5, 97.5])
        return (f"{mins:,.0f} ({m_lo:,.0f}–{m_hi:,.0f})",
                f"{pct:.1f} ({p_lo:.1f}–{p_hi:.1f})")

    rows = []
    for nm in ['FHR', 'MAP']:
        allS = d[f'{nm} alarm samples'].to_numpy(float)
        m_, p_ = fmt(allS)
        rows.append({'Method': nm, 'Alarms': 'All alarms', 'Prediction window': '—',
                     'Alarm time, min (95% CI)': m_, 'Alarm time, % of monitoring (95% CI)': p_})
        for w in [5, 10, 15]:
            corrS = allS - d[f'win{w}_{nm}_alarm_excl_samples'].to_numpy(float)
            m_, p_ = fmt(corrS)
            rows.append({'Method': nm, 'Alarms': 'Excl. interventions', 'Prediction window': f'1–{w} min',
                         'Alarm time, min (95% CI)': m_, 'Alarm time, % of monitoring (95% CI)': p_})
    return pd.DataFrame(rows)
