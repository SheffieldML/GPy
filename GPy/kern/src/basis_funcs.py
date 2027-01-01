# #Copyright (c) 2012, Max Zwiessele (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
import numpy as np
from . import inner_product_ops
from .inner_product import InnerProduct
from ...core.parameterization.param import Param
from GPy.core.parameterization.transformations import Logexp
from GPy.core.parameterization.caching import Cache_this
from ...util.linalg import mdot
from ...util.rng import as_rng


class BasisFuncKernel(InnerProduct):
    _weights_name = "variance"

    def __init__(self, input_dim, variance=1.0, active_dims=None, ARD=False, name="basis func kernel", rng=None):
        """
        Abstract superclass for kernels with explicit basis functions for use in GPy.

        This class does NOT automatically add an offset to the design matrix phi!

        The covariance is a linear kernel on the basis functions, ``phi(X) W phi(X2)'``, where the
        variance is the diagonal of ``W``. A subclass defines ``_phi``. It also defines ``_dphi_dX`` if
        gradients for the inputs are wanted, as sparse models need. If you inherit from one of the
        subclasses and change ``_phi``, change ``_dphi_dX`` to match.
        """
        super(BasisFuncKernel, self).__init__(input_dim, active_dims, name)
        assert self.input_dim == 1, (
            "Basis Function Kernel only implemented for one dimension. Use one kernel per dimension (and add them together) for more dimensions"
        )
        self.ARD = ARD
        if self.ARD:
            phi_test = self._phi(as_rng(rng).normal(0, 1, (1, self.input_dim)))
            variance = variance * np.ones(phi_test.shape[1])
        else:
            variance = np.array(variance)
        self.variance = Param("variance", variance, Logexp())
        self.link_parameter(self.variance)

    @Cache_this(limit=3, ignore_args=())
    def phi(self, X):
        return self._phi(X)

    def _phi(self, X):
        raise NotImplementedError(
            "Overwrite this _phi function, which maps the input X into the higher dimensional space and returns the design matrix Phi"
        )

    def _dphi_dX(self, X):
        raise NotImplementedError(
            "Overwrite this _dphi_dX function, which returns the derivative of each column of Phi with respect to X"
        )

    def _features(self, X):
        phi = self.phi(X)
        return phi if phi.ndim == 2 else phi[:, None]

    def _features_to_X(self, dF, X):
        return np.sum(dF * self._dphi_dX(X), axis=1, keepdims=True)

    def concatenate_offset(self, X):
        """
        Convenience function to add an offset column to phi.
        You can use this function to add an offset (bias on y axis)
        to phi in your custom self._phi(X).
        """
        return np.c_[np.ones((X.shape[0], 1)), X]

    def posterior_inf(self, X=None, posterior=None):
        """
        Do the posterior inference on the parameters given this kernels functions
        and the model posterior, which has to be a GPy posterior, usually found at m.posterior, if m is a GPy model.
        If not given we search for the the highest parent to be a model, containing the posterior, and for X accordingly.
        """
        if X is None:
            try:
                X = self._highest_parent_.X
            except NameError as err:
                raise RuntimeError(
                    "This kernel is not part of a model and cannot be used for posterior inference"
                ) from err
        if posterior is None:
            try:
                posterior = self._highest_parent_.posterior
            except NameError as err:
                raise RuntimeError(
                    "This kernel is not part of a model and cannot be used for posterior inference"
                ) from err
        phi_alpha = self.phi(X) * self.variance
        return (phi_alpha).T.dot(posterior.woodbury_vector), (
            np.eye(phi_alpha.shape[1]) * self.variance - mdot(phi_alpha.T, posterior.woodbury_inv, phi_alpha)
        )


class PolynomialBasisFuncKernel(BasisFuncKernel):
    def __init__(self, input_dim, degree, variance=1.0, active_dims=None, ARD=True, name="polynomial_basis", rng=None):
        """
        A linear segment transformation. The segments start at start, \
        are then linear to stop and constant again. The segments are
        normalized, so that they have exactly as much mass above
        as below the origin.

        Start and stop can be tuples or lists of starts and stops.
        Behaviour of start stop is as np.where(X<start) would do.
        """
        self.degree = degree
        super(PolynomialBasisFuncKernel, self).__init__(input_dim, variance, active_dims, ARD, name, rng=rng)

    @Cache_this(limit=3, ignore_args=())
    def _phi(self, X):
        phi = np.empty((X.shape[0], self.degree + 1))
        for i in range(self.degree + 1):
            phi[:, [i]] = X**i
        return phi

    def _dphi_dX(self, X):
        return np.hstack([i * X ** max(i - 1, 0) for i in range(self.degree + 1)])


class LinearSlopeBasisFuncKernel(BasisFuncKernel):
    def __init__(
        self, input_dim, start, stop, variance=1.0, active_dims=None, ARD=False, name="linear_segment", rng=None
    ):
        """
        A linear segment transformation. The segments start at start, \
        are then linear to stop and constant again. The segments are
        normalized, so that they have exactly as much mass above
        as below the origin.

        Start and stop can be tuples or lists of starts and stops.
        Behaviour of start stop is as np.where(X<start) would do.
        """

        self.start = np.array(start)
        self.stop = np.array(stop)
        super(LinearSlopeBasisFuncKernel, self).__init__(input_dim, variance, active_dims, ARD, name, rng=rng)

    @Cache_this(limit=3, ignore_args=())
    def _phi(self, X):
        phi = np.where(self.start > X, self.start, X)
        phi = np.where(phi > self.stop, self.stop, phi)
        return phi - (self.stop + self.start) / 2.0  # /(.5*(self.stop-self.start)))-1.

    def _dphi_dX(self, X):
        return np.where((self.start < X) & (self.stop > X), 1.0, 0.0)


class ChangePointBasisFuncKernel(BasisFuncKernel):
    """
    The basis function has a changepoint. That is, it is constant, jumps at a
    single point (given as changepoint) and is constant again. You can
    give multiple changepoints. The changepoints are calculated using
    np.where(self.X < self.changepoint), -1, 1)
    """

    def __init__(self, input_dim, changepoint, variance=1.0, active_dims=None, ARD=False, name="changepoint", rng=None):
        self.changepoint = np.array(changepoint)
        super(ChangePointBasisFuncKernel, self).__init__(input_dim, variance, active_dims, ARD, name, rng=rng)

    @Cache_this(limit=3, ignore_args=())
    def _phi(self, X):
        return np.where((self.changepoint > X), -1, 1)

    def _dphi_dX(self, X):
        # Zero except at the steps, where it is not defined.
        return np.zeros((X.shape[0], 1))


class DomainKernel(LinearSlopeBasisFuncKernel):
    """
    Create a constant plateou of correlation between start and stop and zero
    elsewhere. This is a constant shift of the outputs along the yaxis
    in the range from start to stop.
    """

    def __init__(
        self, input_dim, start, stop, variance=1.0, active_dims=None, ARD=False, name="constant_domain", rng=None
    ):
        super(DomainKernel, self).__init__(input_dim, start, stop, variance, active_dims, ARD, name, rng=rng)

    @Cache_this(limit=3, ignore_args=())
    def _phi(self, X):
        phi = np.where((self.start < X) * (self.stop > X), 1, 0)
        return phi  # ((phi-self.start)/(self.stop-self.start))-.5

    def _dphi_dX(self, X):
        # Zero except at the steps, where it is not defined.
        return np.zeros((X.shape[0], 1))


class LogisticBasisFuncKernel(BasisFuncKernel):
    """
    Create a series of logistic basis functions with centers given. The
    slope gets computed by datafit. The number of centers determines the
    number of logistic functions.
    """

    def __init__(
        self,
        input_dim,
        centers,
        variance=1.0,
        slope=1.0,
        active_dims=None,
        ARD=False,
        ARD_slope=True,
        name="logistic",
        rng=None,
    ):
        self.centers = np.atleast_2d(centers)
        if ARD:
            assert ARD_slope, "If we have one variance per center, we want also one slope per center."
        self.ARD_slope = ARD_slope
        if self.ARD_slope:
            self.slope = Param("slope", slope * np.ones(self.centers.size))
        else:
            self.slope = Param("slope", slope)
        super(LogisticBasisFuncKernel, self).__init__(input_dim, variance, active_dims, ARD, name, rng=rng)
        self.link_parameter(self.slope)

    @Cache_this(limit=3, ignore_args=())
    def _phi(self, X):
        phi = 1 / (1 + np.exp(-((X - self.centers) * self.slope)))
        return np.where(np.isnan(phi), 0, phi)  # ((phi-self.start)/(self.stop-self.start))-.5

    def _dphi_dX(self, X):
        phi = self._features(X)
        return phi * (1.0 - phi) * self.slope.values

    def _slope_gradient(self, dF, X):
        """The gradient for the slope, given that for ``phi(X)``."""
        phi = self._features(X)
        dslope = np.sum(dF * phi * (1.0 - phi) * (X - self.centers), axis=0)
        return dslope if self.ARD_slope else np.sum(dslope)

    def update_gradients_full(self, dL_dK, X, X2=None):
        super(LogisticBasisFuncKernel, self).update_gradients_full(dL_dK, X, X2)
        F, F2 = self._feature_pair(X, X2)
        w = self._feature_weights()
        dslope = self._slope_gradient(inner_product_ops.gradients_X(dL_dK, F, F2, w), X)
        if X2 is not None:
            dslope = dslope + self._slope_gradient(inner_product_ops.gradients_X(dL_dK.T, F2, F, w), X2)
        self.slope.gradient = dslope

    def update_gradients_diag(self, dL_dKdiag, X):
        super(LogisticBasisFuncKernel, self).update_gradients_diag(dL_dKdiag, X)
        dF = inner_product_ops.gradients_X_diag(dL_dKdiag, self._features(X), self._feature_weights())
        self.slope.gradient = self._slope_gradient(dF, X)
