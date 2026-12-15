"""The released weights and model definition reproduce stored reference outputs."""
from pathlib import Path

import numpy as np
import torch

from fhr.model import load_model

EXPECTED = Path(__file__).parent / "data" / "model_expected.npz"


def test_model_reproduces_reference_outputs(synthetic_windows):
    model = load_model("cpu")
    with torch.no_grad():
        total, segmental, fhr, cp = model(torch.tensor(synthetic_windows))
    assert total.shape == (4, 360, 5) and segmental.shape == (4, 60, 5)
    assert fhr.shape == (4, 1) and cp.shape == (4, 360, 1)

    ref = np.load(EXPECTED)
    np.testing.assert_allclose(fhr.numpy().ravel(), ref["fhr"], atol=1e-4)
    np.testing.assert_allclose(total[:, :, -1].numpy(), ref["map_forecast"], atol=1e-2)
    np.testing.assert_allclose(cp[:, :, 0].numpy(), ref["cp_scale"], atol=1e-3)


def test_fhr_is_higher_for_falling_pressure(synthetic_windows):
    model = load_model("cpu")
    with torch.no_grad():
        fhr = model(torch.tensor(synthetic_windows))[2].numpy().ravel()
    assert fhr[-1] > fhr[0]          # steepest fall vs. stable pressure
    assert ((fhr >= 0) & (fhr <= 1)).all()
