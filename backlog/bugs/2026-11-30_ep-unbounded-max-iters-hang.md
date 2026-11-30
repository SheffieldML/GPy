---
id: "2026-11-30_ep-unbounded-max-iters-hang"
title: "EP defaults to max_iters=np.inf and hangs on strongly separable classification problems"
status: "Completed"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "bugs"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ep
- convergence
- gradients
---

# Task: Bound `EP.max_iters` by default and document gradient sensitivity to `epsilon`

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

`EPBase.__init__` (`GPy/inference/latent_function_inference/expectation_propagation.py:206`) defaults to `max_iters=np.inf`. On strongly separable binary classification problems with large prior variance, EP site updates fail to satisfy `_stop_criteria` and `EP.expectation_propagation` loops without terminating.

Found during CIP-0016 Phase 4d when probing separable probit data against GPy's `EP(parallel_updates=True, ep_mode="nested")`:
- At `N=20`, `RBF(variance=200.0, lengthscale=3.0)`, `y = (X[:, 0] > 0)`, `EP` did not return within 40 s (and a sweep including `N=20, 60` hit a 900 s timeout).
- The pure fixed-budget implementation (`ep_parallel`) ran 500 sweeps without freezing, with `min(tau)` drifting down to `5.8e-8` at `N=60`.

A related observation from Phase 4d gradient checks: `EP._inference` uses the envelope-theorem gradient `dL_dK = 0.5 * (alpha @ alpha.T - Wi)` (dropping `d log Z_EP / d(tau, v)` at the fixed point). At GPy's default `epsilon=1e-6` (mean squared change `< 1e-6`, i.e. RMS site change `~1e-3`), the residual introduces an `O(1e-4)` error in kernel hyperparameter gradients (`1.80e-4` on the Phase 4d N=20 probit problem), shrinking to `1.93e-7` at `epsilon=1e-12` and `6.85e-14` at `epsilon=1e-24`.

### Reproduction

```python
import numpy as np
import GPy
from GPy.inference.latent_function_inference import EP

N = 20
X = np.linspace(-3, 3, N)[:, None]
y = (X[:, 0] > 0.0).astype(float)[:, None]
K = GPy.kern.RBF(1, variance=200.0, lengthscale=3.0).K(X)
ep = EP(epsilon=1e-12, delta=1.0, parallel_updates=True, ep_mode="nested")
# Hangs indefinitely because max_iters defaults to np.inf:
ep.expectation_propagation(np.zeros(N), K, y, GPy.likelihoods.Bernoulli(), None)
```

## Acceptance Criteria

- [x] `EPBase` has a finite default `max_iters` (or warns/errors cleanly on non-convergence instead of hanging indefinitely), matching GPML `infEP.m`'s bounded-sweep safeguard.
- [x] Non-convergence emits a clear warning (consistent with `Laplace.rasm_mode`) rather than silently returning an unconverged state or looping forever.
- [x] Regression test verifies `EP` terminates on the separable reproduction above.
- [x] Decide whether to tighten default `epsilon` or document its effect on `EP` hyperparameter gradients.
- [x] Existing EP and PEP tests pass.

## Implementation Notes

- Check how GPML `infEP.m` bounds sweeps (`max_sweep = 10` with error on non-convergence) vs GPy's sequential and parallel EP test suite (`test_inference.py`, `test_ep_likelihood.py`, `test_pep.py`) before choosing a finite default `max_iters` (e.g. `100` or `200`, since damped parallel EP can need 20–50 sweeps on hard problems).
- Note that `EP.to_dict` / `_build_from_input_dict` serialises `max_iters`, and `np.inf` in JSON is non-standard; a finite integer default also avoids serialising `Infinity`.
- Deferred from `1.16.0` (already at `rc2`) because changing defaults is a behaviour change for `main`.

## Related

- CIP: `cip/cip0016.md` (Phase 4d barrier report in `cip/cip0016/notes/phase4-experiments.md`)

## Progress Updates

### 2026-11-30
Task created with Proposed status after observing non-termination and default-`epsilon` gradient error during CIP-0016 Phase 4d.

### 2026-11-30 (completed)
- `EPBase` default `max_iters` changed from `np.inf` to `200` (`expectation_propagation.py`). Both `EP` and `EPDTC` sweep loops now call a shared `_warn_if_not_converged`, which emits a `UserWarning` when the budget is exhausted. Converging problems are unchanged and do not warn.
- Decision on `epsilon`: keep the default `1e-6` and document its effect on EP hyperparameter gradients in the `EPBase` docstring. Tightening the default would change every EP result and cost sweeps for all users, so it is left as a separate decision.
- Regression tests in `GPy/testing/test_ep_max_iters.py` (4 tests): default is finite, the separable reproduction terminates with a warning, explicit small `max_iters` warns, and a converging problem does not warn.
- `PARAMZ_INVENTORY.txt` and `API_INVENTORY.txt` regenerated, since the `EP`/`EPDTC` public default changed.
- Full `GPy/testing` run: 1116 passed, 23 skipped. One failure, `test_cython.py::test_state_space_cython_removed`, comes from a stale gitignored build artifact (`GPy/models/state_space_cython.cpython-313-darwin.so`) in the local workspace. It passes on a clean export of `origin/main`.
