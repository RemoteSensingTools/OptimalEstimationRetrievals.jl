# Algorithms

## Linear solvers (`LinearProblem`)

```@docs
LinearProblem
TikhonovL2
TikhonovSmoothness
NNLS
BoxConstrained
L1Regularized
```

## Bayesian linear solvers (`BayesianLinearProblem`)

```@docs
BayesianLinearProblem
RodgersQR
RodgersNormal
FixedGainPlan
prepare_fixed_gain
```

## Nonlinear solvers (`NonlinearProblem`)

```@docs
NonlinearProblem
GaussNewton
SafeguardedGaussNewton
LevenbergMarquardt
SeparableNonlinearProblem
```

## Jacobian strategies

```@docs
AnalyticJacobian
FiniteDiffJacobian
ForwardDiffJacobian
```

## Regularization-parameter selectors

```@docs
FixedAlpha
LCurve
GCV
DiscrepancyPrinciple
```
