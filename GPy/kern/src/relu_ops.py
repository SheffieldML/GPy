"""Pure NumPy primitives for the ReLU kernel (CIP-0021 Phase 4, following CIP-0016).

The kernel is ``variance * (sqrt(P Q) sin(t) + (pi - t) g) / (2 pi)``, where
``cos(t) = g / sqrt(P Q)``, ``g = s + b``, ``P = p + b``, ``Q = q + b`` and ``b`` is
the bias variance. Here ``s`` is the weighted inner product and ``p`` (rows) and
``q`` (columns) are the squared norms.

``sqrt(P Q) sin(t)`` is computed as ``sqrt(P Q - g^2)``, and ``t`` from it with
``arctan2``. This is accurate for nearly parallel inputs, where ``arccos`` is not.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

import math

from ...util.backend import NUMPY, Backend, as_f64

TWO_PI = 2.0 * math.pi


def _sine(g, P, Q, xp):
    """``sqrt(P Q) sin(t)``."""
    return xp.sqrt(xp.maximum(P[:, None] * Q[None, :] - xp.square(g), 0.0))


def relu_k(s, p, q, variance, bias_variance, backend: Backend = NUMPY):
    """The covariance, shape ``(n, m)``."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    g = s + b
    sine = _sine(g, p + b, q + b, xp)
    return (sine + (math.pi - xp.arctan2(sine, g)) * g) * (as_f64(backend, variance) / TWO_PI)


def relu_k_diag(p, variance, bias_variance, backend: Backend = NUMPY):
    """The diagonal of the covariance, where ``s = p = q``."""
    return (p + as_f64(backend, bias_variance)) * (as_f64(backend, variance) / 2.0)


def relu_dk(s, p, q, variance, bias_variance, backend: Backend = NUMPY):
    """``dK/ds`` and ``2 P dK/dp``, which equals ``2 Q dK/dq``. Each has shape ``(n, m)``."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    scale = as_f64(backend, variance) / TWO_PI
    g = s + b
    sine = _sine(g, p + b, q + b, xp)
    return (math.pi - xp.arctan2(sine, g)) * scale, sine * scale


def relu_contract(dL_dK, dk, p, q, bias_variance, backend: Backend = NUMPY):
    """``C``, ``a`` and ``d`` of ``inner_product_ops``, given ``relu_dk``."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    dL_dK = as_f64(backend, dL_dK)
    dk_ds, norm_term = dk
    weighted = dL_dK * norm_term
    return dL_dK * dk_ds, xp.sum(weighted, axis=1) / (p + b) / 2.0, xp.sum(weighted, axis=0) / (q + b) / 2.0


def relu_contract_diag(dL_dKdiag, variance, backend: Backend = NUMPY):
    """``c`` of ``inner_product_ops``."""
    return as_f64(backend, dL_dKdiag) * (as_f64(backend, variance) / 2.0)
