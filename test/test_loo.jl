using MLJ
using LinearAlgebra
using Random
using Test
using SigmaRidgeRegression

# Refit with the same n * λ as in the full sample, omitting infinite penalties.
function refit_loo(X, y, penalties; intercept)
    n = length(y)
    keep = isfinite.(penalties)
    A = X[:, keep]
    λ = penalties[keep]
    if intercept
        A = [ones(n) A]
        λ = [0.0; λ]
    end
    errors = map(1:n) do i
        rows = (1:n) .!= i
        train = A[rows, :]
        b = (train'train + n * Diagonal(λ)) \ (train'y[rows])
        abs2(y[i] - dot(A[i, :], b))
    end
    sum(errors) / n
end

@testset "Leave-one-out predictions with an intercept" begin
    rng = MersenneTwister(41)
    X = randn(rng, 20, 8) .+ 1.5
    y = X[:, 1] .+ randn(rng, 20) .+ 3
    groups = GroupedFeatures([3, 5])
    for decomposition in (:cholesky, :woodbury), center in (true, false)
        λs = [0.15, 1.2]
        model = MultiGroupRidgeRegressor(; groups, λs, decomposition, center, scale=false)
        mach = machine(model, MLJ.table(X), y)
        fit!(mach; verbosity=0)
        @test loo_error(mach.cache) ≈ refit_loo(X, y, group_expand(groups, λs); intercept=center)
    end

    # The accelerated criterion uses the full-sample path in every fold.
    model = LooSigmaRidgeRegressor(; groups, center=true, scale=false,
                                   tuning=DefaultTuning(resolution=6))
    mach = machine(model, MLJ.table(X), y)
    fit!(mach; verbosity=0)
    scores = [refit_loo(X, y, group_expand(groups, λs); intercept=true)
              for λs in report(mach).λs]
    @test report(mach).loos ≈ scores
    @test report(mach).best_loo ≈ minimum(scores)
end
