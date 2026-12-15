import numpy as np
import pytest


def make_synthetic_windows():
    """Four deterministic 90 s observation windows, shape (4, 90, 5): [HR, HR, SBP, DBP, MAP]."""
    t = np.arange(90)[None, :, None]
    base = np.array([70.0, 70.0, 110.0, 60.0, 78.0])[None, None, :]
    drift = np.array([0.0, -0.05, -0.15, -0.30])[:, None, None]      # mmHg per second
    wave = 2.0 * np.sin(2 * np.pi * t / 15.0)
    x = base + wave + drift * t * np.array([0, 0, 1.3, 0.8, 1.0])[None, None, :]
    return x.astype(np.float32)


@pytest.fixture
def synthetic_windows():
    return make_synthetic_windows()
