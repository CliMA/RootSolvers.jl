# RootSolvers.jl Release Notes

main
-------

v1.1.1
-------

- Replaced the unscaled `abs(y) < eps(typeof(y))` early-exit floor in `ResidualTolerance`,
  `SolutionTolerance`, `RelativeSolutionTolerance`, and `RelativeOrAbsoluteSolutionTolerance`
  with an exact-zero check `iszero(y)`. Previously, problems whose residual scale was below
  `eps(FT)` (such as `Float32` residuals smaller than `~1.2e-7`) could report premature
  convergence on the first iterate regardless of the requested tolerance.
- Fixed derivatives through `NewtonsMethod` and `NewtonsMethodAD` for dual-number inputs
  when a residual or step has an exactly zero primal value, such as an initial guess at the
  exact root, where the returned derivative had the wrong sign (ForwardDiff 1) or was zero
  (ForwardDiff 0.10). The step limiter, line search, and finite-difference fallback now
  test primal values, and a limited step passes the partials through unchanged. Results
  for plain floating-point inputs are unchanged.
- CI: Buildkite runs Julia 1.13. GitHub Actions tests Julia 1.10 and 1.13, and
  the docs build on 1.13.

v1.1.0
-------

- Added pre-evaluated endpoint support for the two-point methods: `find_zero(f, MethodType,
  x0, x1, y0, y1, ...)` accepts the endpoint residuals `y0 = f(x0)`, `y1 = f(x1)` so
  if they were already evaluated by the caller (e.g. while scanning for a bracket), they
  can be reused, avoiding redundant function evaluations. Supported for `SecantMethod`,
  `BisectionMethod`, `RegulaFalsiMethod`, and `BrentsMethod`.
- Added `TwoPointSolution`, a GPU-compatible solution type that additionally returns the
  final two-point state `(x0, x1, y0, y1)` of the solver, enabling caller-side convergence
  checks and post-processing.
- Added `NoTolerance`, a convergence criterion to force the solver to run for exactly
  `maxiters` iterations with no data-dependent early exit. This gives uniform per-point
  work in fixed-iteration GPU workloads.
- In the shared bracketing kernel (bisection/regula falsi), a converged solution now
  reports the bracket state *after* incorporating the accepted iterate (relevant only for
  `TwoPointSolution`); returned roots and convergence flags are unchanged.
- Fixed an `UndefVarError` in the bracketing methods when called with `maxiters = 0`
  (or negative, which shouldn't be used); they now return the smaller-residual endpoint with `converged = false` (or as assessed by the tolerance).

v1.0.3
-------

- Improved robustness of Newton's method by implementing an inline finite-difference fallback for singular derivatives. This avoids the loss of iteration history and improves performance by keeping the kernel a single iteration loop.
- Replaced short-circuiting branches (`||`) with bitwise operators (`|`) in tolerance checks and solver loops to improve GPU performance and reduce warp divergence.
