# Written by Mike Smith michaeltsmith.org.uk

import numpy as np

from .integral import IntegratedRBF


class Multidimensional_Integral_Limits(IntegratedRBF):
    """
    Integral kernel, can include limits on each integral value. This kernel allows an n-dimensional
    histogram or binned data to be modelled. The outputs are the counts in each bin. The inputs
    are the end and start points of each bin: Pairs of inputs act as the limits on each bin. So
    inputs 4 and 5 provide the end and start values of each bin in the 3rd dimension.
    The kernel's predictions are the latent function which might have generated those binned results.
    """

    def _limits(self):
        return [(2 * i, 2 * i + 1) for i in range(self.lengthscale.size)]

    def calc_K_xx_wo_variance(self, X):
        """Calculates K_xx without the variance term"""
        return np.prod(self._factors(X, None), axis=0)
