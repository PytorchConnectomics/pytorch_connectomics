"""Bounded, two-sided quadratic continuation hypotheses for measured tube shafts (ZYX nm)."""

from dataclasses import dataclass

import numpy as np

from .junction_features import angle_deg, truncate
from .skeleton_paths import resample


@dataclass
class TunnelPrior:
    curve_nm: np.ndarray
    midpoint_error_nm: float
    turn_deg: float
    flank_rms_nm: tuple[float, float]


def _fit(points, scale):
    section = truncate(points, scale)
    if section is None:
        return None
    samples, _ = resample(section, scale / 16)
    if len(samples) < 5:
        return None
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))] / scale
    basis = np.column_stack((np.ones_like(s), s, s**2))
    if np.unique(s).size < 3:
        return None
    # Center before fitting to retain precision for global microscopy coordinates.
    coefficients = np.linalg.lstsq(basis, samples.astype(float) - points[0], rcond=None)[0]
    coefficients[0] += points[0]
    rms = np.sqrt(np.mean(np.sum((basis @ coefficients - samples) ** 2, axis=1)))
    return coefficients, float(rms)


def _inward_intersection(coeff, plane, normal, max_t):
    poly = coeff @ normal
    poly[0] -= plane @ normal
    roots = np.polynomial.polynomial.polyroots(poly)
    hits = [
        r.real
        for r in roots
        if abs(r.imag) < 1e-7
        and -max_t <= r.real < -1e-9
        and (coeff[1] + 2 * r.real * coeff[2]) @ normal < -1e-6
    ]
    return hits[0] if len(hits) == 1 else None


def quadratic_tunnel(left_nm, right_nm, *, fit_nm, max_extrapolate_nm, step_nm=65.0):
    """Fit each ordered flank from its contact-facing end outward.

    Return a geometric prior and diagnostics. Callers must check rival arms,
    local image evidence and fit agreement before assigning ownership.
    """
    if not all(np.isfinite(x) and x > 0 for x in (fit_nm, max_extrapolate_nm, step_nm)):
        raise ValueError("fit, extrapolation and sample distances must be positive and finite")
    arms = [np.asarray(p, dtype=float) for p in (left_nm, right_nm)]
    if any(p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() for p in arms):
        raise ValueError("flanks must contain finite N by 3 physical coordinates")
    if any(len(p) < 3 for p in arms):
        return None
    gap = arms[1][0] - arms[0][0]
    length = np.linalg.norm(gap)
    if length < 1e-6 or length > 2 * max_extrapolate_nm:
        return None
    normal = gap / length
    plane = (arms[1][0] + arms[0][0]) / 2
    halves, tips, errors, directions = [], [], [], []
    for arm, axis in zip(arms, (normal, -normal)):
        fit = _fit(arm, fit_nm)
        if fit is None:
            return None
        coeff, error = fit
        end = _inward_intersection(coeff, plane, axis, max_extrapolate_nm / fit_nm)
        if end is None:
            return None
        t = np.linspace(0, end, max(3, int(np.ceil(abs(end) * fit_nm / step_nm)) + 1))
        curve = coeff[0] + t[:, None] * coeff[1] + t[:, None] ** 2 * coeff[2]
        if np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() > max_extrapolate_nm:
            return None
        # Anchor at the measured shaft center; taper the residual before midplane.
        curve += (1 - t / end)[:, None] * (arm[0] - curve[0])
        d = coeff[1] + 2 * end * coeff[2]
        directions.append(d / np.linalg.norm(d))
        tips.append(curve[-1].copy())
        halves.append(curve)
        errors.append(error)
    disagreement = float(np.linalg.norm(tips[1] - tips[0]))
    mid = (tips[0] + tips[1]) / 2
    for h in halves:
        w = np.linspace(0, 1, len(h))[:, None]
        h += (3 * w**2 - 2 * w**3) * (mid - h[-1])
    curve = np.concatenate((halves[0], halves[1][-2::-1]))
    return TunnelPrior(curve, disagreement, angle_deg(-directions[0], directions[1]), tuple(errors))
