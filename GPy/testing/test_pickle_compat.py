"""Legacy pickle state shapes for CIP-001D upgrade shims."""

from __future__ import annotations

import pickle

from GPy.inference.latent_function_inference.expectation_propagation import EP, EPDTC
from GPy.inference.latent_function_inference.var_dtc import VarDTC
from GPy.kern.src.psi_comp import PSICOMP_Linear, PSICOMP_RBF


def test_psicomp_empty_state_defaults_chunk_size():
    for cls in (PSICOMP_RBF, PSICOMP_Linear):
        obj = cls.__new__(cls)
        obj.__setstate__({})
        assert obj.chunk_size is None
        assert obj.n_threads == 1


def test_ep_legacy_list_state():
    ep = EP.__new__(EP)
    ep.__setstate__(
        [
            {
                "epsilon": 2e-6,
                "eta": 0.5,
                "delta": 0.8,
                "always_reset": True,
                "max_iters": 50,
                "ep_mode": "nested",
                "parallel_updates": False,
                "loading": False,
                "ga_approx_old": None,
                "_ep_approximation": None,
            },
            [2e-6, 0.5, 0.8],
        ]
    )
    assert ep.always_reset is True
    assert ep.epsilon == 2e-6
    assert ep.ep_mode == "nested"


def test_epdtc_bare_limit_fills_always_reset():
    ep = EPDTC.__new__(EPDTC)
    ep.__setstate__(1)
    assert ep.limit == 1
    assert ep.always_reset is False
    assert ep.ga_approx_old is None
    assert ep.get_trYYT.limit == 1


def test_epdtc_legacy_limit_and_params_list():
    ep = EPDTC.__new__(EPDTC)
    ep.__setstate__([1, [1e-6, 1.0, 1.0]])
    assert ep.limit == 1
    assert ep.epsilon == 1e-6
    assert ep.eta == 1.0
    assert ep.delta == 1.0
    assert ep.always_reset is False


def test_epdtc_roundtrip_preserves_ep_fields():
    ep = EPDTC(always_reset=True, epsilon=3e-6)
    ep.limit = 2
    restored = pickle.loads(pickle.dumps(ep))
    assert restored.always_reset is True
    assert restored.epsilon == 3e-6
    assert restored.limit == 2


def test_vardtc_list_state_with_sparse_linalg():
    inf = VarDTC.__new__(VarDTC)
    inf.__setstate__([4, "lq"])
    assert inf.limit == 4
    assert inf.sparse_linalg == "lq"
