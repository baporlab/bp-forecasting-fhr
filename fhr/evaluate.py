"""Stage 4: labels, predictive performance, tables and figures.

Writes to ``outputs/``:
    summary.txt                          hypotension burden, event prevalence, alarm analysis
    prevalence.csv                       event prevalence per analysis and prediction window
    threshold_metrics_vitaldb_main.csv   confusion matrices at sensitivity-matched thresholds
    bootstrap_ci_vitaldb_main.csv        all performance metrics with 95% confidence intervals
    forward_ppv.csv, alarm_time.csv      alarm analysis
    figures/roc_pr_*.png|tiff            ROC / PR curves and their differences
"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from . import config as C
from . import metrics as M
from .labels import analyse_case
from .preprocess import included_caseids


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _analyse(caseid):
    z = np.load(C.SCORE_DIR / f"{caseid}.npz")
    return analyse_case(z["map"], z["fhr"])


def label_all_cases(n_jobs=8):
    """(case_data_clean, case_data_clean_filt, df_results) for the analysed cohort, in cohort order."""
    caseids = included_caseids()
    res = Parallel(n_jobs=n_jobs)(delayed(_analyse)(c) for c in tqdm(caseids, desc="labels"))
    main = M.apply_valid_mask_per_case([r[0] for r in res])
    filt = M.apply_valid_mask_per_case([r[1] for r in res])
    df_results = pd.DataFrame([r[2] for r in res])
    df_results.insert(0, "caseid", caseids)
    return main, filt, df_results


def prevalence_table(sets):
    rows = []
    for name, case_list in sets.items():
        for w in C.WINDOWS:
            y = M.pool(case_list, f"label_{w}")
            rows.append(dict(set=name, window=w, n=len(y), events=int(y.sum()), prevalence=y.mean()))
    return pd.DataFrame(rows)


def run(n_jobs=8, figures=True):
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    main, filt, df_results = label_all_cases(n_jobs)
    sets = {"All": main, "sensitivity analysis": filt}

    buf = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, buf)):
        total_points = int(df_results["n_points"].sum())
        total_hypo = int(df_results["hypo_samples"].sum())
        total_events = int(df_results["n_events_total"].sum())
        print(f"Cases analysed: {len(df_results):,}\n")
        M.print_burden(df_results)
        print(f"The total number of data points analyzed was {total_points:,}, "
              f"with {total_hypo:,} ({total_hypo / total_points * 100:.1f}%) defined as hypotensive, "
              f"grouped into {total_events:,} hypotensive events.")

        prev = prevalence_table(sets)
        prev.to_csv(C.OUT_DIR / "prevalence.csv", index=False)
        print("\n[Event prevalence = proportion of prediction times with a positive label]")
        print(prev.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        ppv = M.forward_ppv_table(df_results)
        ppv.to_csv(C.OUT_DIR / "forward_ppv.csv")
        alarm = M.alarm_time_table(df_results)
        alarm.to_csv(C.OUT_DIR / "alarm_time.csv", index=False)
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print("\n[Forward analysis: PPV]")
            print(ppv.T)
            print(f"\n[Total alarm time]  FHR threshold > {C.FHR_ALARM_THRESHOLD}, MAP < {C.MAP_ALARM_THRESHOLD}")
            print(f"Monitoring time: {df_results['Monitoring_time_min'].sum():,.0f} min")
            print(alarm.to_string(index=False))

        thr_tables, _ = M.run_threshold_analysis(sets, C.OUT_DIR / "threshold_metrics_vitaldb_main.csv")
        M.run_bootstrap(sets, thr_tables, C.OUT_DIR / "bootstrap_ci_vitaldb_main.csv")
    (C.OUT_DIR / "summary.txt").write_text(buf.getvalue())

    if figures:
        from . import figures as F
        F.roc_pr_curves(sets)
        F.roc_pr_differences(sets)
