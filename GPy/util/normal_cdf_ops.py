"""Gaussian CDF helpers from Seeger's Cody rational approximations (CIP-0016 Phase 4b).

``log_pdf_normal``, ``cdf_normal``, ``log_cdf_normal`` and ``deriv_log_cdf_normal`` evaluate
log φ, Φ, log Φ and φ/Φ robustly in both tails. They follow the original C implementation in
Seeger's ``SpecfunServices.h``.

Each function takes the array namespace ``xp`` as its first argument, so the same code runs on
NumPy and on JAX (``Backend.special``). The scalar branches of the original code become
``xp.where`` selections. Each branch is evaluated on guarded inputs, so an unselected lane cannot
produce a warning, a NaN, or an inf that reaches the output. The selected values are the ones the
scalar code returns.
"""

from __future__ import annotations

M_LN2PI = 1.83787706640934533908193770913
M_LN2 = 0.69314718055994530941723212146
M_SQRTPI = 1.77245385090551602729816748334
M_SQRT2 = 1.41421356237309504880168872421

ERF_CODY_LIMIT1 = 0.6629
ERF_CODY_LIMIT2 = 5.6569

# weights for the erf helpers
P1_ERF = [
    3.05326634961232344e-1,
    3.60344899949804439e-1,
    1.25781726111229246e-1,
    1.60837851487422766e-2,
    6.58749161529837803e-4,
    1.63153871373020978e-2,
]
Q1_ERF = [
    2.56852019228982242e0,
    1.87295284992346047e0,
    5.27905102951428412e-1,
    6.05183413124413191e-2,
    2.33520497626869185e-3,
]
P2_ERF = [
    5.64188496988670089e-1,
    8.88314979438837594e0,
    6.61191906371416295e1,
    2.98635138197400131e2,
    8.81952221241769090e2,
    1.71204761263407058e3,
    2.05107837782607147e3,
    1.23033935479799725e3,
    2.15311535474403846e-8,
]
Q2_ERF = [
    1.57449261107098347e1,
    1.17693950891312499e2,
    5.37181101862009858e2,
    1.62138957456669019e3,
    3.29079923573345963e3,
    4.36261909014324716e3,
    3.43936767414372164e3,
    1.23033935480374942e3,
]
P3_ERF = [
    3.16112374387056560e0,
    1.13864154151050156e2,
    3.77485237685302021e2,
    3.20937758913846947e3,
    1.85777706184603153e-1,
]
Q3_ERF = [2.36012909523441209e1, 2.44024637934444173e2, 1.28261652607737228e3, 2.84423683343917062e3]

# The smallest positive normal float64 (np.finfo(float).tiny), as a literal so this module needs no NumPy.
_TINY = 2.2250738585072014e-308


def log_pdf_normal(z):
    """log φ(z) for a standard normal, written with no array namespace."""
    return -0.5 * (M_LN2PI + z * z)


def _erf_r3(y):
    """Cody's R3 rational in ``y >= 0`` (no branch)."""
    nom = y * P3_ERF[4]
    den = y
    for i in range(3):
        nom = (nom + P3_ERF[i]) * y
        den = (den + Q3_ERF[i]) * y
    return (nom + P3_ERF[3]) / (den + Q3_ERF[3])


def _erf_helper(xp, x):
    """Cody's helper for ``x > 0``, selected between its two rational forms by ``x >= ERF_CODY_LIMIT2``."""
    big = x >= ERF_CODY_LIMIT2

    # x >= ERF_CODY_LIMIT2: Q(x) = 1 + sqrt(pi) y R1(y), y = 2 / x^2
    xb = xp.where(big, x, ERF_CODY_LIMIT2)
    yb = 2.0 / (xb * xb)
    res = yb * P1_ERF[5]
    den = yb
    for i in range(4):
        res = (res + P1_ERF[i]) * yb
        den = (den + Q1_ERF[i]) * yb
    r_big = 1.0 - M_SQRTPI * yb * (res + P1_ERF[4]) / (den + Q1_ERF[4])

    # x < ERF_CODY_LIMIT2: Q(x) = sqrt(pi) y R2(y), y = x / sqrt(2)
    xs = xp.where(big, 1.0, x)
    ys = xs / M_SQRT2
    res = ys * P2_ERF[8]
    den = ys
    for i in range(7):
        res = (res + P2_ERF[i]) * ys
        den = (den + Q2_ERF[i]) * ys
    r_small = M_SQRTPI * ys * (res + P2_ERF[7]) / (den + Q2_ERF[7])

    return xp.where(big, r_big, r_small)


def cdf_normal(xp, z):
    """Φ(z) for a standard normal, accurate in both tails."""
    small = xp.abs(z) < ERF_CODY_LIMIT1
    neg = (z < 0.0) & ~small

    # |z| < ERF_CODY_LIMIT1: Phi(z) = (1 + y R3(y^2))/2, y = z/sqrt(2)
    zs = xp.where(small, z, 0.0)
    r_small = 0.5 * (1.0 + (zs / M_SQRT2) * _erf_r3(0.5 * zs * zs))

    # z < 0: Phi(z) = N(z) Q(-z) / (-z)
    zn = xp.where(neg, z, -1.0)
    r_neg = xp.exp(log_pdf_normal(zn)) * _erf_helper(xp, -zn) / (-zn)

    # z >= 0 and |z| >= ERF_CODY_LIMIT1
    zp = xp.where(neg | small, 1.0, z)
    r_pos = 1.0 - xp.exp(log_pdf_normal(zp)) * _erf_helper(xp, zp) / zp

    return xp.where(small, r_small, xp.where(neg, r_neg, r_pos))


def log_cdf_normal(xp, z):
    """log Φ(z) for a standard normal, accurate in both tails."""
    small = xp.abs(z) < ERF_CODY_LIMIT1
    neg = (z < 0.0) & ~small

    zs = xp.where(small, z, 0.0)
    r_small = xp.log1p((zs / M_SQRT2) * _erf_r3(0.5 * zs * zs)) - M_LN2

    zn = xp.where(neg, z, -1.0)
    r_neg = log_pdf_normal(zn) - xp.log(-zn) + xp.log(_erf_helper(xp, -zn))

    zp = xp.where(neg | small, 1.0, z)
    r_pos = xp.log1p(-(xp.exp(log_pdf_normal(zp))) * _erf_helper(xp, zp) / zp)

    return xp.where(small, r_small, xp.where(neg, r_neg, r_pos))


def deriv_log_cdf_normal(xp, z):
    """φ(z)/Φ(z), the derivative of log Φ(z), accurate in both tails."""
    small = xp.abs(z) < ERF_CODY_LIMIT1
    neg = (z < 0.0) & ~small

    zs = xp.where(small, z, 0.0)
    r_small = 2.0 * xp.exp(log_pdf_normal(zs)) / (1.0 + (zs / M_SQRT2) * _erf_r3(0.5 * zs * zs))

    zn = xp.where(neg, z, -1.0)
    r_neg = -zn / _erf_helper(xp, -zn)

    zp = xp.where(neg | small, 1.0, z)
    t = xp.exp(log_pdf_normal(zp))
    r_pos = t / (1.0 - t * _erf_helper(xp, zp) / zp)

    return xp.where(small, r_small, xp.where(neg, r_neg, r_pos))
