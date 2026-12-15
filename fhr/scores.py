"""Stage 3: FHR score and MAP comparator at every prediction time (every 20 s).

Output per case: ``data/scores/<caseid>.npz`` with
    fhr : FHR score on a 0-1 scale (NaN where the 90 s observation window has missing values)
    map : mean MAP of the preceding 20 s (NaN where that window has missing values)
"""
import numpy as np
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

from . import config as C
from .model import load_model, pick_device
from .preprocess import included_caseids


def sliding_windows(full_array, obs_len=C.OBS_LEN, map_len=C.MAP_LEN, stride=C.STRIDE):
    """Observation windows (n, 90, 5) and comparator windows (n, 20, 5) ending at the same time points.

    Returns (obs_segments, map_segments, end_indices); end index = prediction time in seconds.
    """
    total_len = full_array.shape[0]
    ends = list(range(max(obs_len, map_len), total_len + 1, stride))
    if not ends:
        return np.zeros((0, obs_len, 5)), np.zeros((0, map_len, 5)), []
    obs = np.stack([full_array[e - obs_len:e] for e in ends])
    mp = np.stack([full_array[e - map_len:e] for e in ends])
    return obs, mp, ends


@torch.no_grad()
def fhr_scores(model, obs_segments, device, batch_size=4096):
    """FHR score (0-1) of each observation window; NaN for windows with missing values."""
    out = np.full((len(obs_segments), 1), np.nan, dtype=np.float32)
    nan_mask = np.isnan(obs_segments).any(axis=(1, 2))
    valid_segments = obs_segments[~nan_mask]
    if len(valid_segments) > 0:
        preds = []
        for i in range(0, len(valid_segments), batch_size):
            x = torch.tensor(valid_segments[i:i + batch_size], dtype=torch.float32, device=device)
            _, _, pred_label, _ = model(x, teacher_forcing=False)
            preds.append(pred_label.detach().cpu().numpy().reshape(-1, 1))
        out[~nan_mask] = np.concatenate(preds)
    return out.ravel()


def map_scores(map_segments):
    """Mean MAP (last channel) of each 20 s window; NaN for windows with missing values."""
    out = np.full((len(map_segments), 1), np.nan, dtype=np.float32)
    nan_mask = np.isnan(map_segments).any(axis=(1, 2))
    valid_segments = map_segments[~nan_mask]
    if len(valid_segments) > 0:
        out[~nan_mask] = valid_segments[:, :, -1].mean(axis=1).reshape(-1, 1)
    return out.ravel()


_MODEL = {}


def _score_cases(caseids, device_name, threads):
    """Worker: score a list of cases (one model per process)."""
    if device_name == "cpu":
        torch.set_num_threads(threads)
    device = torch.device(device_name)
    if device_name not in _MODEL:
        _MODEL[device_name] = load_model(device)
    model = _MODEL[device_name]
    for caseid in caseids:
        f = C.SCORE_DIR / f"{caseid}.npz"
        if f.exists():
            continue
        features = np.load(C.FEATURE_DIR / f"{caseid}.npy")
        obs, mp, _ = sliding_windows(features)
        tmp = C.SCORE_DIR / f"{caseid}.tmp.npz"
        np.savez(tmp, fhr=fhr_scores(model, obs, device), map=map_scores(mp))
        tmp.rename(f)
    return len(caseids)


def run(device="auto", n_jobs=8, threads_per_job=2):
    """CPU: n_jobs processes with threads_per_job threads each (much faster than one process).
    GPU: a single process."""
    C.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(device)
    print("device:", device)
    todo = [c for c in included_caseids() if not (C.SCORE_DIR / f"{c}.npz").exists()]
    if device.type != "cpu":
        _score_cases(todo, device.type, None)
        return
    chunks = [todo[i:i + 20] for i in range(0, len(todo), 20)]
    Parallel(n_jobs=n_jobs)(delayed(_score_cases)(ch, "cpu", threads_per_job)
                            for ch in tqdm(chunks, desc="score (chunks of 20 cases)"))
