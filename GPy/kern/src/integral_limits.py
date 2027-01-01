# Written by Mike Smith michaeltsmith.org.uk

from .integral import IntegratedRBF


class Integral_Limits(IntegratedRBF):
    """
    Integral kernel. This kernel allows 1d histogram or binned data to be modelled.
    The outputs are the counts in each bin. The inputs (on two dimensions) are the end and start points of each bin.
    The kernel's predictions are the latent function which might have generated those binned results.
    """

    def _limits(self):
        return [(0, 1)]
