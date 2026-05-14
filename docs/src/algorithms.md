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
```

## Nonlinear solvers (`NonlinearProblem`)

```@docs
NonlinearProblem
GaussNewton
LevenbergMarquardt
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
