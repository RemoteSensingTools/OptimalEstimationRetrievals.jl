using Documenter
using OptimalEstimationRetrievals

DocMeta.setdocmeta!(OptimalEstimationRetrievals, :DocTestSetup,
                    :(using OptimalEstimationRetrievals, LinearAlgebra); recursive=true)

makedocs(;
    modules=[OptimalEstimationRetrievals],
    sitename="OptimalEstimationRetrievals.jl",
    authors="cfranken",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://remotesensingtools.github.io/OptimalEstimationRetrievals.jl",
    ),
    pages=[
        "Home" => "index.md",
        "Theory" => "theory.md",
        "Algorithms" => "algorithms.md",
        "Examples" => [
            "Linear retrieval"     => "examples/linear_retrieval.md",
            "Nonlinear profile"    => "examples/nonlinear_profile.md",
            "Separable retrieval"  => "examples/separable_retrieval.md",
            "Sparse retrieval"     => "examples/sparse_retrieval.md",
        ],
        "API reference" => "api.md",
    ],
    warnonly=true,   # tolerate missing docstrings during early development
)

deploydocs(;
    repo="github.com/RemoteSensingTools/OptimalEstimationRetrievals.jl",
    devbranch="main",
    push_preview=true,
)
