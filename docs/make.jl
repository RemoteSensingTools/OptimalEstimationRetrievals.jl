using Documenter
using OptimalEstimation

DocMeta.setdocmeta!(OptimalEstimation, :DocTestSetup,
                     :(using OptimalEstimation, LinearAlgebra); recursive=true)

makedocs(;
    modules=[OptimalEstimation],
    sitename="OptimalEstimation.jl",
    authors="cfranken",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://cfranken.github.io/OptimalEstimation.jl",
    ),
    pages=[
        "Home" => "index.md",
        "Theory" => "theory.md",
        "Algorithms" => "algorithms.md",
        "Examples" => [
            "Linear retrieval"     => "examples/linear_retrieval.md",
            "Nonlinear profile"    => "examples/nonlinear_profile.md",
            "Sparse retrieval"     => "examples/sparse_retrieval.md",
        ],
        "API reference" => "api.md",
    ],
    warnonly=true,   # tolerate missing docstrings during early development
)

deploydocs(;
    repo="github.com/cfranken/OptimalEstimation.jl",
    devbranch="main",
    push_preview=true,
)
