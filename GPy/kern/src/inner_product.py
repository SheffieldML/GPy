# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np

from GPy.core.parameterization.caching import Cache_this

from . import inner_product_ops
from .kern import Kern


class InnerProduct(Kern):
    """
    Base class for kernels that depend on their inputs through a weighted inner product.

    It is to ``inner_product_ops`` what ``Stationary`` is to distance. The covariance is
    a function of ``s = x' W y`` and, for some kernels, of ``p = x' W x`` and
    ``q = y' W y``. This class is internal, and not exported from ``GPy.kern`` (CIP-0021).

    A subclass names its parameters:

    - ``_weights_name``: the diagonal of ``W``
    - ``_variance_name``: a factor that multiplies the covariance, or ``None``
    - ``_bias_name``: a constant added to ``s``, and to ``p`` and ``q`` if they are used, or ``None``

    It sets ``_uses_norms`` if it uses ``p`` and ``q``. Unless it is a linear kernel, ``K = s``, it defines:

    - ``_k(s, p, q)`` and ``_k_diag(p)``: the covariance, and its diagonal
    - ``_dk(s, p, q)``: whatever ``_contract`` needs that does not depend on ``dL_dK``
    - ``_contract(dL_dK, X, X2)``: ``C``, ``a`` and ``d`` of ``inner_product_ops``
    - ``_contract_diag(dL_dKdiag, p)``: ``c`` of ``inner_product_ops``
    - ``_d2k(s, p, q)``: for ``gradients_XX``; optional

    The products, the covariance and ``_dk`` are cached, as they depend only on the inputs
    and the kernel parameters. Nothing that depends on ``dL_dK`` may be cached: it can
    change while the inputs and the parameters do not.
    """

    _weights_name = "variances"
    _variance_name = None
    _bias_name = None
    _uses_norms = False
    ARD = False

    # The defaults are those of a linear kernel, K = s.

    def _k(self, s, p, q):
        return s

    def _k_diag(self, p):
        return p

    def _dk(self, s, p, q):
        raise NotImplementedError

    def _contract(self, dL_dK, X, X2):
        return dL_dK, None, None

    def _contract_diag(self, dL_dKdiag, p):
        return dL_dKdiag

    def _d2k(self, s, p, q):
        """``ds``, ``dss``, ``dsq``, ``dps`` and ``dpq`` of ``inner_product_ops.second_gradients_X``.

        ``p`` and ``q`` broadcast with ``s``. Only for a kernel without a map of its inputs.
        """
        raise NotImplementedError("the second derivatives for the inputs are not implemented for this kernel")

    # An optional map applied to the inputs before the inner product.

    def _features(self, X):
        return X

    def _feature_weights(self):
        return getattr(self, self._weights_name).values

    def _features_to_X(self, dF, X):
        """The gradient for ``X``, given that for ``_features(X)``."""
        return dF

    def _features_to_weights(self, dw):
        """The gradient for the weights, given that for ``_feature_weights()``."""
        return dw

    def _feature_pair(self, X, X2):
        return self._features(X), None if X2 is None else self._features(X2)

    # Cached: nothing here depends on dL_dK.

    @Cache_this(limit=3, ignore_args=())
    def _products(self, X, X2=None):
        w = self._feature_weights()
        F, F2 = self._feature_pair(X, X2)
        s = inner_product_ops.inner_product(F, F2, w)
        if not self._uses_norms:
            return s, None, None
        p = inner_product_ops.squared_norm(F, w)
        return s, p, p if F2 is None else inner_product_ops.squared_norm(F2, w)

    @Cache_this(limit=3, ignore_args=())
    def _partials(self, X, X2=None):
        return self._dk(*self._products(X, X2))

    @Cache_this(limit=3, ignore_args=())
    def K(self, X, X2=None):
        return self._k(*self._products(X, X2))

    def _norms(self, X):
        return inner_product_ops.squared_norm(self._features(X), self._feature_weights())

    def Kdiag(self, X):
        return self._k_diag(self._norms(X))

    def _set_gradients(self, dL_dK, K, dw, dbias):
        getattr(self, self._weights_name).gradient = self._features_to_weights(dw)
        if self._variance_name is not None:
            variance = getattr(self, self._variance_name)
            variance.gradient = np.sum(dL_dK * K()) / variance.values
        if self._bias_name is not None:
            getattr(self, self._bias_name).gradient = dbias

    def update_gradients_full(self, dL_dK, X, X2=None):
        C, a, d = self._contract(dL_dK, X, X2)
        F, F2 = self._feature_pair(X, X2)
        dw = inner_product_ops.gradients_weights(C, F, F2, a, d, ARD=self.ARD)
        dbias = np.sum(C) if a is None else np.sum(C) + np.sum(a) + np.sum(d)
        self._set_gradients(dL_dK, lambda: self.K(X, X2), dw, dbias)

    def update_gradients_diag(self, dL_dKdiag, X):
        c = self._contract_diag(dL_dKdiag, self._norms(X))
        dw = inner_product_ops.gradients_weights_diag(c, self._features(X), ARD=self.ARD)
        self._set_gradients(dL_dKdiag, lambda: self.Kdiag(X), dw, np.sum(c))

    def gradients_X(self, dL_dK, X, X2=None):
        C, a, d = self._contract(dL_dK, X, X2)
        F, F2 = self._feature_pair(X, X2)
        return self._features_to_X(inner_product_ops.gradients_X(C, F, F2, self._feature_weights(), a, d), X)

    def gradients_X_X2(self, dL_dK, X, X2=None):
        """The gradients for ``X`` and ``X2``. They are equal if ``X2`` is ``None``."""
        C, a, d = self._contract(dL_dK, X, X2)
        w = self._feature_weights()
        F, F2 = self._feature_pair(X, X2)
        dX = self._features_to_X(inner_product_ops.gradients_X(C, F, F2, w, a, d), X)
        if X2 is None:
            return dX, dX
        return dX, self._features_to_X(inner_product_ops.gradients_X(C.T, F2, F, w, d, a), X2)

    def gradients_X_diag(self, dL_dKdiag, X):
        c = self._contract_diag(dL_dKdiag, self._norms(X))
        return self._features_to_X(inner_product_ops.gradients_X_diag(c, self._features(X), self._feature_weights()), X)

    def gradients_XX(self, dL_dK, X, X2=None):
        s, p, q = self._products(X, X2)
        if self._uses_norms:
            p, q = p[:, None], q[None, :]
        dK = inner_product_ops.second_gradients_X(*self._d2k(s, p, q), X, X2, self._feature_weights())
        return np.asarray(dL_dK)[:, :, None, None] * dK

    def gradients_XX_diag(self, dL_dKdiag, X):
        p = self._norms(X)
        dK = inner_product_ops.second_gradients_X_diag(*self._d2k(p, p, p), X, self._feature_weights())
        return np.reshape(dL_dKdiag, (-1, 1, 1)) * dK
