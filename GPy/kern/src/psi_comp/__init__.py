# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np

from GPy.core.parameterization import Pickleable
from GPy.core.parameterization.caching import Cache_this
from GPy.core.parameterization import variational
# from linear_psi_comp import LINEAr


class PSICOMP(Pickleable):
    def psicomputations(self, kern, Z, qX, return_psi2_n=False):
        raise NotImplementedError("Abstract method!")

    def psiDerivativecomputations(self, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, qX):
        raise NotImplementedError("Abstract method!")

    def _setup_observers(self):
        pass

    @Cache_this(limit=3, ignore_args=(0,))
    def _derivative_slot(self, kern, Z, qX):
        """An empty dictionary, replaced when the kernel parameters, ``Z`` or ``qX`` change."""
        return {}

    def _cached_derivatives(self, compute, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, qX):
        """
        ``compute`` with the same arguments, or its last result if they have not changed.

        A model asks for the gradients of the kernel parameters, ``Z`` and ``qX`` in three
        calls, and one computation gives all of them. ``dL_dpsi0``, ``dL_dpsi1`` and
        ``dL_dpsi2`` are compared by value. They can change while the kernel and the inputs
        do not, for example when only the noise variance does, and ``Cache_this`` does not
        see a change to a plain array in place.
        """
        dL = (dL_dpsi0, dL_dpsi1, dL_dpsi2)
        if not all(isinstance(d, np.ndarray) for d in dL):
            return compute(kern, *dL, Z, qX)
        slot = self._derivative_slot(kern, Z, qX)
        if "dL" not in slot or not all(map(np.array_equal, dL, slot["dL"])):
            result = compute(kern, *dL, Z, qX)
            slot["dL"] = tuple(d.copy() for d in dL)
            slot["result"] = result
        return slot["result"]


from .gaussherm import PSICOMP_GH
from . import rbf_psi_comp, linear_psi_comp, ssrbf_psi_comp, sslinear_psi_comp


class PSICOMP_RBF(PSICOMP):
    def __init__(self, chunk_size=None, n_threads=1):
        # Optional row-chunking / threading for NormalPosterior psi (CIP-0010 / PyDeepGP CIP-0001 R12).
        # Defaults preserve the historical single-block behaviour.
        self.chunk_size = chunk_size
        self.n_threads = n_threads

    def __setstate__(self, state):
        # Pre-chunking pickles restore an empty dict; fill defaults after update.
        super(PSICOMP_RBF, self).__setstate__(state)
        if not hasattr(self, "chunk_size"):
            self.chunk_size = None
        if not hasattr(self, "n_threads"):
            self.n_threads = 1

    def psicomputations(self, kern, Z, variational_posterior, return_psi2_n=False):
        # Bypass Cache_this when chunking: cache keys ignore ``self``, so a stale
        # entry could otherwise outlive a chunk_size / n_threads change.
        if self.chunk_size is not None:
            return self._psicomp_compute(kern, Z, variational_posterior, return_psi2_n)
        return self._psicomp_compute_cached(kern, Z, variational_posterior, return_psi2_n)

    @Cache_this(limit=3, ignore_args=(0,))
    def _psicomp_compute_cached(self, kern, Z, variational_posterior, return_psi2_n=False):
        return self._psicomp_compute(kern, Z, variational_posterior, return_psi2_n)

    def _psicomp_compute(self, kern, Z, variational_posterior, return_psi2_n=False):
        variance, lengthscale = kern.variance, kern.lengthscale
        if isinstance(variational_posterior, variational.NormalPosterior):
            return rbf_psi_comp.psicomputations(
                variance,
                lengthscale,
                Z,
                variational_posterior,
                return_psi2_n=return_psi2_n,
                chunk_size=self.chunk_size,
                n_threads=self.n_threads,
            )
        elif isinstance(variational_posterior, variational.SpikeAndSlabPosterior):
            return ssrbf_psi_comp.psicomputations(variance, lengthscale, Z, variational_posterior)
        else:
            raise ValueError("unknown distriubtion received for psi-statistics")

    def psiDerivativecomputations(self, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior):
        if self.chunk_size is not None:
            return self._psiDer_compute(kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior)
        return self._cached_derivatives(
            self._psiDer_compute, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior
        )

    def _psiDer_compute(self, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior):
        variance, lengthscale = kern.variance, kern.lengthscale
        if isinstance(variational_posterior, variational.NormalPosterior):
            return rbf_psi_comp.psiDerivativecomputations(
                dL_dpsi0,
                dL_dpsi1,
                dL_dpsi2,
                variance,
                lengthscale,
                Z,
                variational_posterior,
                chunk_size=self.chunk_size,
                n_threads=self.n_threads,
            )
        elif isinstance(variational_posterior, variational.SpikeAndSlabPosterior):
            return ssrbf_psi_comp.psiDerivativecomputations(
                dL_dpsi0, dL_dpsi1, dL_dpsi2, variance, lengthscale, Z, variational_posterior
            )
        else:
            raise ValueError("unknown distriubtion received for psi-statistics")


class PSICOMP_Linear(PSICOMP):
    def __init__(self, chunk_size=None, n_threads=1):
        self.chunk_size = chunk_size
        self.n_threads = n_threads

    def __setstate__(self, state):
        super(PSICOMP_Linear, self).__setstate__(state)
        if not hasattr(self, "chunk_size"):
            self.chunk_size = None
        if not hasattr(self, "n_threads"):
            self.n_threads = 1

    def psicomputations(self, kern, Z, variational_posterior, return_psi2_n=False):
        if self.chunk_size is not None:
            return self._psicomp_compute(kern, Z, variational_posterior, return_psi2_n)
        return self._psicomp_compute_cached(kern, Z, variational_posterior, return_psi2_n)

    @Cache_this(limit=3, ignore_args=(0,))
    def _psicomp_compute_cached(self, kern, Z, variational_posterior, return_psi2_n=False):
        return self._psicomp_compute(kern, Z, variational_posterior, return_psi2_n)

    def _psicomp_compute(self, kern, Z, variational_posterior, return_psi2_n=False):
        variances = kern.variances
        if isinstance(variational_posterior, variational.NormalPosterior):
            return linear_psi_comp.psicomputations(
                variances,
                Z,
                variational_posterior,
                return_psi2_n=return_psi2_n,
                chunk_size=self.chunk_size,
                n_threads=self.n_threads,
            )
        elif isinstance(variational_posterior, variational.SpikeAndSlabPosterior):
            return sslinear_psi_comp.psicomputations(variances, Z, variational_posterior)
        else:
            raise ValueError("unknown distriubtion received for psi-statistics")

    def psiDerivativecomputations(self, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior):
        if self.chunk_size is not None:
            return self._psiDer_compute(kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior)
        return self._cached_derivatives(
            self._psiDer_compute, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior
        )

    def _psiDer_compute(self, kern, dL_dpsi0, dL_dpsi1, dL_dpsi2, Z, variational_posterior):
        variances = kern.variances
        if isinstance(variational_posterior, variational.NormalPosterior):
            return linear_psi_comp.psiDerivativecomputations(
                dL_dpsi0,
                dL_dpsi1,
                dL_dpsi2,
                variances,
                Z,
                variational_posterior,
                chunk_size=self.chunk_size,
                n_threads=self.n_threads,
            )
        elif isinstance(variational_posterior, variational.SpikeAndSlabPosterior):
            return sslinear_psi_comp.psiDerivativecomputations(
                dL_dpsi0, dL_dpsi1, dL_dpsi2, variances, Z, variational_posterior
            )
        else:
            raise ValueError("unknown distriubtion received for psi-statistics")


from . import ssrbf_psi_gpucomp
from .rbf_psi_gpucomp import PSICOMP_RBF_GPU
