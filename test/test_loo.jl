using MLJ
using LinearAlgebra
using Random
using Test
using SigmaRidgeRegression
import StatsBase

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

@testset "Woodbury near interpolation" begin
    rng = MersenneTwister(31)
    n, p = 20, 100
    X = randn(rng, n, p)
    y = randn(rng, n)
    groups = GroupedFeatures([30, 70])
    λs = [1e-6, 2e-6]
    penalties = group_expand(groups, λs)
    for center in (true, false)
        model = MultiGroupRidgeRegressor(; groups, λs, center, scale=false, decomposition=:woodbury)
        mach = machine(model, MLJ.table(X), y)
        fit!(mach; verbosity=0)
        expected = refit_loo(X, y, penalties; intercept=center)
        @test loo_error(mach.cache) ≈ expected rtol=1e-7
        w = mach.cache
        β = (w.X'w.X + n * Diagonal(penalties)) \ (w.X'w.Y)
        @test w.β_curr ≈ β rtol=1e-7
    end
end

@testset "Woodbury leave-one-out paths" begin
    rng = MersenneTwister(59)
    X = randn(rng, 16, 90)
    y = X[:, 1] + randn(rng, 16)
    groups = GroupedFeatures([20, 70])
    tuning = DefaultTuning(resolution=5)
    for center in (true, false)
        models = (SingleGroupRidgeRegressor(; groups, center),
                  MultiGroupRidgeRegressor(; groups, center),
                  SigmaRidgeRegressor(; groups, center))
        for ridge in models
            mach = machine(LooRidgeRegressor(; ridge, tuning), MLJ.table(X), y)
            fit!(mach; verbosity=0)
            w = mach.cache
            r = report(mach)
            # Refit every candidate on the same standardized data.
            ref = BasicGroupRidgeWorkspace(; X=w.X, Y=w.Y, groups, intercept=center,
                                            XtXpΛ_chol=WoodburyRidgePredictor(w.X))
            @test r.loos ≈ [fit!(ref, λ) for λ in r.λs]
            fit!(ref, r.best_λs)
            @test w.λs == r.best_λs
            @test w.β_curr ≈ ref.β_curr
            @test w.leverage_store ≈ ref.leverage_store
            @test loo_error(w) ≈ r.best_loo
        end
    end

    # With many small groups, only the common penalty needs a single kernel.
    small = GroupedFeatures(fill(10, 9))
    ridge = SingleGroupRidgeRegressor(; groups=small)
    w = StatsBase.fit(ridge, X, y, small)
    @test length(SigmaRidgeRegression._loo_kernels(w, ridge, tuning)) == 1
    sigma = SigmaRidgeRegressor(; groups=small)
    @test isnothing(SigmaRidgeRegression._loo_kernels(w, sigma, tuning))
end
