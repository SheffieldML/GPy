# Copyright (c) 2012-2014, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
import numpy as np
from paramz.transformations import Transformation, __fixed__
from paramz.core.parameter_core import Parameterizable
from functools import reduce


class Priorizable(Parameterizable):
    def __init__(self, name, default_prior=None, *a, **kw):
        super(Priorizable, self).__init__(*a, name=name, **kw)
        self._default_prior_ = default_prior
        from paramz.core.index_operations import ParameterIndexOperations

        self.add_index_operation("priors", ParameterIndexOperations())
        if self._default_prior_ is not None:
            self.set_prior(self._default_prior_)

    def __setstate__(self, state):
        super(Priorizable, self).__setstate__(state)
        # self._index_operations['priors'] = self.priors

    # ===========================================================================
    # Prior Operations
    # ===========================================================================
    def set_prior(self, prior, warning=True):
        """
        Set the prior for this object to prior.
        :param :class:`~GPy.priors.Prior` prior: a prior to set for this parameter
        :param bool warning: whether to warn if another prior was set for this parameter
        """
        repriorized = self.unset_priors()
        self._add_to_index_operations(self.priors, repriorized, prior, warning)

        from .domains import _REAL, _POSITIVE, _NEGATIVE

        if prior.domain is _POSITIVE:
            self._constrain_for_prior(_POSITIVE, self.constrain_positive, warning)
        elif prior.domain is _NEGATIVE:
            self._constrain_for_prior(_NEGATIVE, self.constrain_negative, warning)
        elif prior.domain is _REAL:
            rav_i = self._raveled_index()
            assert all(
                all(False if c is __fixed__ else c.domain is _REAL for c in con)
                for con in self.constraints.properties_for(rav_i)
            ), "Domain of prior and constraint have to match, please unconstrain if you REALLY wish to use this prior"

    def _constrain_for_prior(self, domain, constrain, warning):
        """Apply the constraint for a prior on ``domain``, unless one already fits.

        An existing transform of the same domain is kept. Replacing it with the
        default (``Exponent`` becoming ``Logexp``) would change the unconstrained
        density, its mode and any integration done in unconstrained space
        (backlog bug ``set-prior-overwrites-transform``). Fixed entries are not
        touched when the transform is kept. Otherwise the default is applied, and
        fixed entries keep both their fixed status and their values.
        """
        if self._has_compatible_transform(domain):
            return
        # Applying the default constraint unfixes entries and rewrites their values
        # (``initialize`` takes the absolute value). Keep the fixed entries fixed.
        fixed = self._fixed_local_indices()
        if fixed.size == 0:
            constrain(warning)
            return
        fixed_values = np.array(self[fixed], copy=True)
        constrain(warning)
        self[fixed] = fixed_values
        self[fixed].fix(warning=False)

    def _fixed_local_indices(self):
        """Indices, into this handle's values, of the entries that are fixed."""
        fixed_flags = [
            any(c is __fixed__ for c in con) for con in self.constraints.properties_for(self._raveled_index())
        ]
        return np.flatnonzero(fixed_flags)

    def _has_compatible_transform(self, domain):
        """True when every unfixed entry has exactly one transform, of ``domain``, and there is at least one."""
        matched = False
        for con in self.constraints.properties_for(self._raveled_index()):
            if any(c is __fixed__ for c in con):
                continue
            transforms = [c for c in con if isinstance(c, Transformation)]
            if len(transforms) != 1 or transforms[0].domain is not domain:
                return False
            matched = True
        return matched

    def unset_priors(self, *priors):
        """
        Un-set all priors given (in *priors) from this parameter handle.
        """
        return self._remove_from_index_operations(self.priors, priors)

    def log_prior(self):
        """evaluate the prior"""
        if self.priors.size == 0:
            return 0.0
        x = self.param_array
        # evaluate the prior log densities
        log_p = reduce(lambda a, b: a + b, (p.lnpdf(x[ind]).sum() for p, ind in self.priors.items()), 0)

        # account for the transformation by evaluating the log Jacobian (where things are transformed)
        log_j = 0.0
        priored_indexes = np.hstack([i for p, i in self.priors.items()])
        for c, j in self.constraints.items():
            if not isinstance(c, Transformation):
                continue
            for jj in j:
                if jj in priored_indexes:
                    log_j += c.log_jacobian(x[jj])
        return log_p + log_j

    def _log_prior_gradients(self):
        """evaluate the gradients of the priors"""
        if self.priors.size == 0:
            return 0.0
        x = self.param_array
        ret = np.zeros(x.size)
        # compute derivate of prior density
        [np.put(ret, ind, p.lnpdf_grad(x[ind])) for p, ind in self.priors.items()]
        # add in jacobian derivatives if transformed
        priored_indexes = np.hstack([i for p, i in self.priors.items()])
        for c, j in self.constraints.items():
            if not isinstance(c, Transformation):
                continue
            for jj in j:
                if jj in priored_indexes:
                    ret[jj] += c.log_jacobian_grad(x[jj])
        return ret
