# Benchmark suite for OptimalEstimationRetrievals.
#
# Run from the package root:
#     julia --project=benchmark benchmark/benchmarks.jl
#
# Optionally save baseline results:
#     julia --project=benchmark -e 'include("benchmark/benchmarks.jl"); BenchmarkTools.save("benchmark/baseline.json", results)'

using BenchmarkTools, OptimalEstimationRetrievals, LinearAlgebra, Random, Printf

const SUITE = BenchmarkGroup()

# Each (n, m) pair: measurements × state. Cover a span typical for retrievals.
const SIZES = [(100, 10), (1_000, 50), (5_000, 200)]

function setup_bayesian(n, m)
    Random.seed!(42 + n + m)
    K = randn(n, m)
    xtrue = randn(m); xₐ = zeros(m)
    σ = 0.05
    y = K * xtrue .+ σ .* randn(n)
    Sₐ = Diagonal(fill(1.0, m))
    Sₑ = Diagonal(fill(σ^2, n))
    return BayesianLinearProblem(K, y, xₐ, Sₐ, Sₑ)
end

# ---------- Fixed gain (OCO/SIF-sized hot path) ----------
SUITE["FixedGain"] = BenchmarkGroup()
let prob = setup_bayesian(100, 10)
    plan = prepare_fixed_gain(prob)
    sol = InverseSolution(prob)
    SUITE["FixedGain"]["100x10"] =
        @benchmarkable solve!($sol, $plan, $(prob.y))
end

# ---------- Rodgers QR ----------
SUITE["RodgersQR"] = BenchmarkGroup()
for (n, m) in SIZES
    prob = setup_bayesian(n, m)
    ws = allocate_workspace(prob, RodgersQR())
    sol = InverseSolution(prob)
    SUITE["RodgersQR"]["$(n)x$(m)"] =
        @benchmarkable solve!($sol, $prob, $(RodgersQR()), $ws)
end

# ---------- Rodgers Normal ----------
SUITE["RodgersNormal"] = BenchmarkGroup()
for (n, m) in SIZES
    prob = setup_bayesian(n, m)
    ws = allocate_workspace(prob, RodgersNormal())
    sol = InverseSolution(prob)
    SUITE["RodgersNormal"]["$(n)x$(m)"] =
        @benchmarkable solve!($sol, $prob, $(RodgersNormal()), $ws)
end

# ---------- Tikhonov L2 ----------
SUITE["TikhonovL2"] = BenchmarkGroup()
for (n, m) in SIZES
    Random.seed!(1 + n + m)
    K = randn(n, m); y = randn(n)
    prob = LinearProblem(K, y)
    alg = TikhonovL2(0.1)
    ws = allocate_workspace(prob, alg)
    sol = InverseSolution(prob)
    SUITE["TikhonovL2"]["$(n)x$(m)"] = @benchmarkable solve!($sol, $prob, $alg, $ws)
end

# ---------- Tikhonov Smoothness (2nd order) ----------
SUITE["TikhonovSmoothness2"] = BenchmarkGroup()
for (n, m) in SIZES
    Random.seed!(2 + n + m)
    K = randn(n, m); y = randn(n)
    prob = LinearProblem(K, y)
    alg = TikhonovSmoothness(0.1; order=2)
    ws = allocate_workspace(prob, alg)
    sol = InverseSolution(prob)
    SUITE["TikhonovSmoothness2"]["$(n)x$(m)"] =
        @benchmarkable solve!($sol, $prob, $alg, $ws)
end

println("Running benchmarks…")
results = run(SUITE; verbose=true, seconds=2)
println("\n=== Summary (median time per solve!) ===")
for (group_name, group) in results
    println("• ", group_name)
    for (k, v) in group
        med = BenchmarkTools.median(v)
        @printf("    %-12s  time=%9.2f μs  alloc=%6d  mem=%6d B\n",
                k, med.time / 1_000, med.allocs, med.memory)
    end
end
