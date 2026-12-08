"""
    OptimalEstimationRetrievals

A collection of linear and nonlinear inverse-problem solvers built around
multiple dispatch. Choose a problem (`LinearProblem`, `BayesianLinearProblem`,
`NonlinearProblem`) and an algorithm (`RodgersQR`, `RodgersNormal`,
`TikhonovL2`, `TikhonovSmoothness`, `NNLS`, `BoxConstrained`, `L1Regularized`)
and dispatch via `solve(problem, algorithm)`.
"""
module OptimalEstimationRetrievals

using LinearAlgebra
using SparseArrays
using DocStringExtensions

# Forward declarations so type files can refer across includes
function solve end
function solve! end

include("types/jacobian.jl")
include("types/problems.jl")
include("types/algorithms.jl")
include("types/solution.jl")
include("types/workspace.jl")

include("utils.jl")
include("operators.jl")
include("diagnostics.jl")

include("jacobian/interface.jl")
include("jacobian/finite_diff.jl")

include("solvers/linear_lsq.jl")
include("solvers/rodgers.jl")
include("solvers/fixed_gain.jl")
include("solvers/tikhonov.jl")
include("solvers/reg_selection.jl")
include("solvers/l1.jl")

include("nonlinear/convergence.jl")
include("nonlinear/gauss_newton.jl")
include("nonlinear/levenberg_marquardt.jl")
include("nonlinear/separable.jl")
include("nonlinear/batch.jl")

# Problem types
export AbstractInverseProblem,
       LinearProblem,
       BayesianLinearProblem,
       NonlinearProblem,
       SeparableNonlinearProblem

# Solver algorithm types
export AbstractSolverAlgorithm,
       RodgersQR, RodgersNormal,
       TikhonovL2, TikhonovSmoothness,
       NNLS, BoxConstrained, L1Regularized

# Regularization parameter selectors
export AbstractRegParamSelector,
       FixedAlpha, LCurve, GCV, DiscrepancyPrinciple

# Nonlinear iteration strategies
export AbstractNonlinearStrategy,
       GaussNewton, SafeguardedGaussNewton, LevenbergMarquardt

# Jacobian strategies
export AbstractJacobianMethod,
       AnalyticJacobian, FiniteDiffJacobian, ForwardDiffJacobian

# Solution + workspace
export InverseSolution, allocate_workspace, set_initial_guess!

# Repeated fixed-system Bayesian retrievals
export FixedGainPlan, prepare_fixed_gain

# Core API
export solve, solve!, solve_batch, BatchFitStatus, BatchStopCriterion,
       BatchLineSearch, BacktrackingSearch, FullStepSearch, batch_line_search,
       BatchStopping, ResolutionStopping, LegacyStopping

# Diagnostics
export averaging_kernel, gain_matrix, degrees_of_freedom,
       measurement_degrees_of_freedom, information_content, posterior_std

end # module
