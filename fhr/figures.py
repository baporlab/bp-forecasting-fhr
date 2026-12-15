"""Figures: ROC / PR curves, their differences with bootstrap bands, and an example forecast."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import trapezoid
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from . import config as C
from .metrics import KEYS, patient_histograms, pool

WINDOWS = C.WINDOWS
COLORS = {'FHR': '#C0392B', 'MAP': '#2C6FBB'}
SAVE_DPI = 300
FIG_DIR = C.OUT_DIR / "figures"


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'saved: {C.rel(path)}')


def _slug(set_name):
    return set_name.replace(" ", "_").lower()


def roc_pr_curves(sets):
    """ROC and precision-recall curves; the dashed line in each PR panel is the event prevalence."""
    for set_name, case_list in sets.items():
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))

        for col, w in enumerate(WINDOWS):
            ax_roc, ax_pr = axes[0, col], axes[1, col]
            y = pool(case_list, f'label_{w}').astype(int)
            ax_roc.set_title(f'{w.replace("min", "-min")} prediction window')

            if y.sum() == 0 or y.sum() == len(y):
                for ax in (ax_roc, ax_pr):
                    ax.text(0.5, 0.5, 'ROC/PR not defined\n(no positive labels)',
                            ha='center', va='center', transform=ax.transAxes)
                continue

            for method in ['FHR', 'MAP']:
                s = pool(case_list, KEYS[method])
                fpr, tpr, _ = roc_curve(y, s)
                prec, rec, _ = precision_recall_curve(y, s)
                ax_roc.plot(fpr, tpr, color=COLORS[method], lw=1.0,
                            label=f'{method} (AUROC {auc(fpr, tpr):.3f})')
                ax_pr.plot(rec, prec, color=COLORS[method], lw=1.0,
                           label=f'{method} (AUPRC {auc(rec, prec):.3f})')

            base = y.mean()
            ax_roc.plot([0, 1], [0, 1], ls='--', color='grey', lw=0.8)
            ax_pr.axhline(y.mean(), ls='--', color='grey', lw=0.8)
            ax_pr.annotate(f'Prevalence {base * 100:.1f}%',
                           xy=(0.5, base), xytext=(0, 2), textcoords='offset points',
                           ha='center', va='bottom', fontsize=6.5, color='grey')

            ax_roc.set_xlabel('1 − Specificity'); ax_roc.set_ylabel('Sensitivity')
            ax_pr.set_xlabel('Recall (Sensitivity)'); ax_pr.set_ylabel('Precision (PPV)')
            for ax, loc in [(ax_roc, 'lower right'), (ax_pr, 'upper right')]:
                ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
                leg = ax.legend(loc=loc, fontsize=6.5, frameon=True, fancybox=False,
                                edgecolor='black', framealpha=0.5)
                leg.get_frame().set_linewidth(0.8)

        fig.suptitle(f'VitalDB dataset: {set_name}', fontsize=12)
        fig.tight_layout()
        _save(fig, f'roc_pr_{_slug(set_name)}')


# ── Difference curves with patient-level bootstrap bands ─────────────────
GRID = np.linspace(0, 1, 201)
DIFF_COLOR = '#555555'
YLIM = (-0.01, 0.1)


def curves_from_counts(p, n):
    """Counts in descending score order -> ROC points, PR points, AUROC, AUPRC (trapezoidal)."""
    tp = np.cumsum(p); fp = np.cumsum(n)
    tpr = np.r_[0, tp / tp[-1]]; fpr = np.r_[0, fp / fp[-1]]
    prec = np.r_[1, tp / np.maximum(tp + fp, 1)]; rec = tpr
    return fpr, tpr, rec, prec, trapezoid(tpr, fpr), trapezoid(prec, rec)


def boot_interp(pos, neg, seed, n_boot=C.N_BOOT):
    """Point-estimate curves + bootstrap curves (interpolated on GRID). The same seed is used for
    FHR and MAP, so the resamples are paired."""
    rng = np.random.default_rng(seed)
    fpr, tpr, rec, prec, a1, a2 = curves_from_counts(pos.sum(0), neg.sum(0))
    est = (np.interp(GRID, fpr, tpr), np.interp(GRID, rec, prec), a1, a2)

    n_pat = pos.shape[0]
    roc_b = np.full((n_boot, len(GRID)), np.nan)
    pr_b = np.full((n_boot, len(GRID)), np.nan)
    au_b = np.full((n_boot, 2), np.nan)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)   # resample patients with replacement
        p, n = w @ pos, w @ neg
        if p.sum() == 0 or n.sum() == 0:
            continue
        fpr, tpr, rec, prec, a1, a2 = curves_from_counts(p, n)
        roc_b[b] = np.interp(GRID, fpr, tpr)
        pr_b[b] = np.interp(GRID, rec, prec)
        au_b[b] = a1, a2
    return est, roc_b, pr_b, au_b


def _ci(a):
    return np.nanpercentile(a, [2.5, 97.5], axis=0)


def roc_pr_differences(sets):
    """FHR − MAP difference in sensitivity (at equal specificity) and in PPV (at equal recall), with 95% CI."""
    for s_idx, (set_name, case_list) in enumerate(sets.items()):
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))

        for col, w in enumerate(WINDOWS):
            ax_roc, ax_pr = axes[0, col], axes[1, col]
            ax_roc.set_title(f'{w.replace("min", "-min")} prediction window')
            seed = C.SEED + 100 * s_idx + col

            res = {}
            for method in ['FHR', 'MAP']:
                pos, neg = patient_histograms(case_list, KEYS[method], f'label_{w}')
                res[method] = boot_interp(pos, neg, seed)

            (roc_F, pr_F, aurF, aupF), roc_bF, pr_bF, au_bF = res['FHR']
            (roc_M, pr_M, aurM, aupM), roc_bM, pr_bM, au_bM = res['MAP']

            d_roc, d_roc_ci = roc_F - roc_M, _ci(roc_bF - roc_bM)
            d_pr, d_pr_ci = pr_F - pr_M, _ci(pr_bF - pr_bM)
            d_au_ci = _ci(au_bF - au_bM)

            ax_roc.fill_between(GRID, d_roc_ci[0], d_roc_ci[1], color=DIFF_COLOR, alpha=0.3, lw=0, label='95% CI')
            ax_roc.plot(GRID, d_roc, color=DIFF_COLOR, lw=1.5,
                        label=f'Δ Sensitivity (FHR − MAP)\n'
                              f'(ΔAUROC {aurF - aurM:.3f} [{d_au_ci[0, 0]:.3f}–{d_au_ci[1, 0]:.3f}])')
            ax_roc.set_xlim(0, 1)
            ax_roc.set_xlabel('1 − Specificity')
            ax_roc.set_ylabel('Δ Sensitivity (FHR − MAP)')

            ax_pr.fill_between(GRID, d_pr_ci[0], d_pr_ci[1], color=DIFF_COLOR, alpha=0.3, lw=0, label='95% CI')
            ax_pr.plot(GRID, d_pr, color=DIFF_COLOR, lw=1.5,
                       label=f'Δ PPV (FHR − MAP)\n'
                             f'(ΔAUPRC {aupF - aupM:.3f} [{d_au_ci[0, 1]:.3f}–{d_au_ci[1, 1]:.3f}])')
            ax_pr.set_xlim(0, 1)
            ax_pr.set_xlabel('Recall (Sensitivity)')
            ax_pr.set_ylabel('Δ PPV (FHR − MAP)')

            for ax in (ax_roc, ax_pr):
                ax.axhline(0, ls='--', color='black', lw=0.8)
                leg = ax.legend(loc='upper right', fontsize=7, frameon=True, fancybox=False,
                                edgecolor='black', framealpha=1, handlelength=1.5)
                leg.get_frame().set_linewidth(0.8)
                ax.grid(alpha=0.25)

        for a in axes.ravel():
            a.set_ylim(*YLIM)

        fig.suptitle(f'VitalDB dataset: {set_name}', fontsize=12)
        fig.tight_layout()
        _save(fig, f'roc_pr_diff_{_slug(set_name)}')


# ── Example forecast ─────────────────────────────────────────────────────
def example_forecast(caseid, t, alpha=0.10, device="cpu"):
    """Forecast made at second `t` of case `caseid`, with the conformal prediction interval.

    Observation window = [t−90, t), forecast and ground truth = [t, t+360).
    """
    from .model import load_model

    features = np.load(C.FEATURE_DIR / f"{caseid}.npy")
    if t < C.OBS_LEN or t + C.PRED_LEN > len(features):
        raise ValueError(f"t must be between {C.OBS_LEN} and {len(features) - C.PRED_LEN} for case {caseid}")
    x, y = features[t - C.OBS_LEN:t], features[t:t + C.PRED_LEN]
    if np.isnan(x).any():
        raise ValueError("the observation window contains missing values; choose another time")

    # Conformal scaling factors (estimated on a held-out calibration set of the development cohort)
    cal = np.load(C.CALIBRATION)
    k = int(np.where(np.isclose(cal['alphas'], alpha))[0][0])
    q_t = cal['q_t'][k]                                   # (360,) one factor per forecast horizon

    model = load_model(device)
    with torch.no_grad():
        pred, _, pred_label, pred_cp = model(torch.tensor(x[None], dtype=torch.float32, device=device))

    input_vals = x[:, -1]
    true_vals = y[:, -1]
    pred_vals = pred[0, :, -1].cpu().numpy()
    pred_interval = pred_cp[0, :, -1].cpu().numpy()
    fhr = pred_label[0].cpu().item()
    map_now = np.mean(input_vals[-C.MAP_LEN:])

    lower_bound = pred_vals - q_t * pred_interval
    upper_bound = pred_vals + q_t * pred_interval
    n_in, n_out = len(input_vals), len(pred_vals)
    pred_x = np.arange(0, n_out)
    full_x = np.concatenate([np.arange(-n_in, 0), pred_x])

    shade = 0.25
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axvspan(-n_in, 0, color='#2C6FBB', alpha=shade, lw=0, label='Observation window')
    ax.axvspan(n_out - 60, n_out, color='#F1C40F', alpha=shade, lw=0, label='Target window')
    ax.fill_between(pred_x, lower_bound, upper_bound, color='#E67E22', alpha=shade, lw=0,
                    label=f'{(1 - alpha) * 100:.0f}% conformal prediction interval')
    ax.plot(full_x, np.concatenate([input_vals, pred_vals]), color='red', label='Forecast')
    ax.plot(full_x, np.concatenate([input_vals, true_vals]), color='blue', label='Observed')
    ax.axhline(C.IOH_THRESHOLD, color='0.4', ls='--', lw=1.0, label='MAP 65 mmHg')
    ax.set_xlim(-110, 380); ax.set_xticks([-90, 0, 90, 180, 270, 360]); ax.set_ylim(30, 130)
    ax.set_xlabel('Time from prediction time (s)'); ax.set_ylabel('MAP (mmHg)')
    ax.grid(True)
    ax.set_title(f"VitalDB case {caseid}, prediction time {t} s")
    ax.text(0.058, 0.95, f"MAP: {map_now:.0f} mmHg\nFHR: {int(round(fhr * 100))}",
            transform=ax.transAxes, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='0.8', alpha=0.8))
    ax.legend(loc='upper right', ncol=2, fontsize=7)
    fig.tight_layout()
    _save(fig, f'example_case{caseid}_t{t}')
    print(f"case {caseid}, t {t} s | MAP {map_now:.1f} | FHR {fhr * 100:.1f}")
