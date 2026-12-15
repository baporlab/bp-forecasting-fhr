"""All analysis settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ── Files ────────────────────────────────────────────────────────────────
WEIGHTS = ROOT / "weights" / "fhr_lstm.pth"
CALIBRATION = ROOT / "weights" / "conformal_calibration.npz"
DATA_DIR = ROOT / "data"                # downloaded / derived VitalDB data (never committed)
FEATURE_DIR = DATA_DIR / "features"     # one file per case: 1 Hz features, shape (T, 5)
SCORE_DIR = DATA_DIR / "scores"         # one file per case: FHR score and MAP comparator every 20 s
OUT_DIR = ROOT / "outputs"              # tables and figures

# ── Waveform preprocessing ───────────────────────────────────────────────
FS = 100                 # Hz, sampling rate used for the arterial waveform
MIN_VALID = 25           # mmHg; samples outside [MIN_VALID, MAX_VALID) are artifact
MAX_VALID = 200
MIN_RUN = 90 * FS        # a valid run must last at least 90 s
SMOOTH_WIN = 3           # samples (30 ms moving average)

# ── Prediction windows ───────────────────────────────────────────────────
OBS_LEN = 90             # s, observation window = model input
MAP_LEN = 20             # s, window of the MAP comparator
STRIDE = 20              # s, a prediction is made every 20 s
PRED_LEN = 360           # s, forecast horizon of the model
ROWS_PER_MIN = 60 // STRIDE

# ── Outcome and alarms ───────────────────────────────────────────────────
IOH_THRESHOLD = 65       # mmHg; hypotension = MAP < 65 for >= 1 min
FHR_ALARM_THRESHOLD = 23     # FHR alarm: FHR > 23 for 1 min
MAP_ALARM_THRESHOLD = 72     # MAP alarm: MAP < 72 for 1 min

# ── Performance analysis ─────────────────────────────────────────────────
WINDOWS = ["5min", "10min", "15min"]
MAP_THRESHOLDS = [-72, -73, -74]     # on the score scale map_score = −MAP
TOL = 0.001              # FHR sensitivity may fall below MAP sensitivity by at most 0.1 percentage points
N_BOOT = 1000            # patient-level bootstrap resamples
SEED = 42


def rel(path):
    """Path relative to the repository root, for log messages."""
    try:
        return Path(path).resolve().relative_to(ROOT)
    except ValueError:
        return path
