# CIP-0016 Phase 4d: Laplace and EP experiments

Status: experiment report. It records barriers only. It does not choose Laplace or EP, and it does
not change `GPy/inference/latent_function_inference/laplace.py` or
`expectation_propagation.py`. The choice comes later, after this report is reviewed.

Code: `cip/cip0016/experiments/phase4_laplace_ep.py` (outside the package; nothing imports it).
Tests: `GPy/testing/test_cip0016_phase4d_laplace_ep.py` (21 tests).

## What was built

- `laplace_mode(K, y, n_iter, tol, backend)`: Newton mode finding for Bernoulli probit, in the
  stable form of Rasmussen and Williams Algorithm 3.1, with a fixed budget. A step that meets the
  objective test is accepted, and later steps are frozen with `xp.where`.
- `ep_parallel(K, y, n_sweeps, damping, tol, backend)`: parallel EP site updates (all sites from
  the same posterior, then damped), with the same freeze rule. Convergence follows GPy's
  `EP._stop_criteria`. The site update uses `bernoulli_ops.moments_match_ep_probit`.

## Parity with GPy (NumPy)

Non-separable data (probit labels from a smooth latent function):

| Setting | Laplace iterations | max abs f_hat diff | abs log p diff | EP sweeps | max abs tau diff | max abs mu diff | abs log Z diff |
|---|---|---|---|---|---|---|---|
| N=20, var 2, ls 1 | 5 | 1.1e-13 | 7.1e-14 | 11 | 5.1e-15 | 3.4e-14 | 5.7e-13 |

A wider probe (N in {20, 60, 120}; variance and lengthscale in {(0.5, 1), (2, 1), (20, 3)};
damping in {1.0, 0.5}; 18 settings) gave LML differences at most 3e-11 for both methods. Laplace
took 5 to 6 iterations and EP took 7 to 26 sweeps. GPy did not fail on any of these settings.

## Barriers

### Separable data (labels `y = (x > 0)`)

| Setting | Laplace | EP (pure) | EP (GPy) |
|---|---|---|---|
| N=20, var 2, ls 1 | 6 iterations, matches GPy to 1e-13 | 11 sweeps, matches GPy | returns |
| N=20, var 20, ls 3 | 8 iterations, matches GPy to 1e-13 | 41 sweeps, matches GPy | returns |
| N=20, var 200, ls 3 | 10 iterations, finite | 500 sweeps (budget), no freeze | did not return within 40 s |
| N=60, var 2, ls 1 | converges | 18 sweeps, matches GPy | returns |
| N=60, var 200, ls 3 | 10 iterations, LML -6.0165370 (GPy -6.0165371, diff 5.5e-8) | 500 sweeps (budget), no freeze; min tau 5.8e-8; LML -9.43 | not run (no return) |

Findings:

1. **EP does not freeze on strongly separable data.** At N=60, variance 200, the sites keep moving
   after 500 sweeps, and the smallest site precision falls to 5.8e-8. The LML (-9.43) is far from the Laplace
   value (-6.02). We do not know yet whether the EP value is wrong or the EP fixed point does not
   exist here. This is recorded in `test_ep_separable_does_not_freeze`.
2. **GPy's EP does not return on the same problem.** `EP.expectation_propagation` has no iteration
   cap by default, so it can loop without end. The first probe hit its 900 s timeout with no
   output, and a separate call on N=20, variance 200 did not return within 40 s. Any production
   comparison must set a cap, or it will hang.
3. **Laplace stays stable.** On all separable settings it converges in 6 to 10 Newton steps, and
   its LML agrees with GPy's `Laplace` to 1e-7 or better. GPy's stopping rule differs slightly
   from ours (the 5.5e-8 gap at N=60, variance 200).

### JAX and `jit`

4. **Non-PD Cholesky returns NaN, and does not raise.** `jnp.linalg.cholesky` on a matrix that is not
   positive definite returns NaN, both eagerly and under `jit`. NumPy's `jitchol` instead adds
   jitter and retries, and raises if that fails. Under JAX the failure is silent: NaN propagates into
   the LML without an error. Any `jit` path must check for NaN explicitly, or it must not rely on
   the exception.
5. **The unrolled budget sets the compile time.** The loops are unrolled under `jit`, so the
   compile time grows with `n_sweeps` and `n_iter`. A JIT parity test with 200 EP sweeps took about
   79 s (eager and `jit` runs together). With 40 sweeps the same test took about 4.5 s. The Laplace
   JIT test with a budget of 30 took about 3 s.
6. **Freezing removes early exit.** The freeze rule (`xp.where` with a `done` flag) keeps the traced
   graph static and works under `jit` and `grad`. The cost is that every step runs for the full
   budget, under NumPy as well. There is no early exit.

### Control flow and tolerance

7. **No `while`, no line search.** GPy's Laplace uses a Newton loop with its own tolerance, and
   EP uses `_stop_criteria` on the mean squared change in `tau` and `v`. The pure versions use the
   same criteria, but the loop runs for a fixed count. Both give the same answer on non-separable
   data to about 1e-13.
8. **Freezing counts are discrete.** A tolerance that sits near a step's change could freeze one
   step earlier or later under a different backend. We did not observe this. The tests
   compare frozen output across budgets, and JAX against NumPy at the converged value.

### Gradients

9. **Laplace `dL_dK` through the unrolled iteration matches GPy's `Laplace` to machine precision.**
   Both GPy's `dL_dK` and JAX's `jax.grad` of `laplace_mode(...).log_marginal` are asymmetric as
   raw matrices (`|G - G.T| ≈ 0.05` on the N=20 problem: GPy leaves the implicit term
   `Ki_f @ dL_dfhat.T @ I_KW_i` unsymmetrised, and JAX's `cholesky` reads one triangle of `B`).
   Contracted with symmetric `dK/dtheta`, only the symmetric part `0.5 * (G + G.T)` enters
   hyperparameter gradients:
   - Non-separable N=20, var 2, ls 1: `max |sym(JAX) - sym(GPy)| = 7.86e-14`, kernel parameter
     gradient diff `8.68e-13`, central FD diff `1.01e-9`.
   - Non-separable N=40, var 20, ls 3: `max |sym(JAX) - sym(GPy)| = 6.22e-14`, param diff `6.82e-14`.
   - Separable N=20, var 20, ls 3: `max |sym(JAX) - sym(GPy)| = 3.48e-15`, param diff `1.88e-14`.
10. **EP `dL_dK` matches GPy's envelope-theorem gradient only when EP is tightly converged.**
    GPy's `EP._inference` uses `0.5 * (alpha @ alpha.T - Wi)` (R&W Section 5.5.2; GPML `infEP.m`),
    which drops `d log Z_EP / d(tau, v)` at the fixed point. Unrolled `jax.grad` differentiates the
    finite-sweep map directly (matching central FD to `1.27e-9` at `tol=1e-12`). On the N=20
    problem, the gap between GPy and JAX tracks the stopping residual:
    - `tol = 1e-6` (GPy default, 6 sweeps): `max |sym(JAX) - GPy| = 3.56e-5`, param diff `1.80e-4`.
    - `tol = 1e-12` (11 sweeps): `7.45e-8`, param diff `1.93e-7`.
    - `tol = 1e-24` (22 sweeps): `2.91e-14`, param diff `6.85e-14`.
    - `tol = 0` (60 sweeps, no freeze): `1.39e-15`, param diff `1.94e-15`.
11. **Note on `laplace.py` `FIXME`s.** `Laplace` itself has no determinant bug; the determinant
    `FIXME` at `laplace.py:480` is in the unused `LaplaceBlock` subclass and is a false alarm
    (`-0.5 * log|I + KW|` is already right for a stacked `M x M` matrix). The real gradient-breaking
    `FIXME-HACK` in `Laplace` is at `laplace.py:370`, which clips negative `W` to `1e-6` for
    non-log-concave likelihoods such as `StudentT`. That bug is tracked separately in
    `backlog/bugs/2026-11-30_laplace-negative-curvature-clipping.md`.

## What this report does not decide

- Whether Laplace or parallel EP is the right inference for the Bernoulli probit in this codebase.
  The separable-data result favours Laplace on stability, but that is a barrier finding, not a
  design choice.
- Whether the EP value at N=60, variance 200 is correct. This needs a reference (for example a
  quadrature or a sampler) before any conclusion.
- Any production change to `laplace.py` or `expectation_propagation.py`. Per the CIP, those stay
  as they are in this phase.
