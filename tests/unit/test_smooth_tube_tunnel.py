import numpy as np
import pytest

from connectomics.error_correction.smooth_tubes import quadratic_tunnel


def arms():
    s = np.linspace(800.0, 4000.0, 41)
    return [np.column_stack((sign * s, 0.00003 * s**2, s * 0)) for sign in (-1, 1)]


def fit(a, b):
    return quadratic_tunnel(a, b, fit_nm=2000.0, max_extrapolate_nm=2000.0)


def test_curved_tube_and_reversal():
    a, b = arms()
    r = fit(a, b)
    assert r is not None and r.turn_deg < 4 and r.midpoint_error_nm < 1
    assert np.linalg.norm(r.curve_nm[len(r.curve_nm) // 2]) < 10
    np.testing.assert_allclose(r.curve_nm, fit(b, a).curve_nm[::-1], atol=1e-5)
    np.testing.assert_allclose(r.curve_nm[[0, -1]], [a[0], b[0]])


def test_right_angle_and_short_arm():
    a, b = arms()
    r = fit(a, b[:, [1, 0, 2]])
    assert r is None or r.turn_deg > 40 or r.midpoint_error_nm > 500
    assert fit(a[:3], b) is None


def test_outward_flanks_and_invalid_units():
    a, b = arms()
    assert fit(a[::-1], b[::-1]) is None
    with pytest.raises(ValueError):
        quadratic_tunnel(a, b, fit_nm=-1, max_extrapolate_nm=1)
