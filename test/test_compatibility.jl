using SigmaRidgeRegression
using MLJ
using LinearAlgebra
using Random
using Test
import Tables

@testset "Ridge inputs" begin
    X = ones(4, 3)
    y = ones(4)
    groups = GroupedFeatures([1, 2])
    model = SingleGroupRidgeRegressor()
    @test_throws DimensionMismatch StatsBase.fit(model, X, y[1:3], groups)
    @test_throws DimensionMismatch StatsBase.fit(model, X, y, GroupedFeatures([4]))
    @test_throws DimensionMismatch MultiGroupRidgeRegressor(; groups, λs=[1.0])
    model.decomposition = :invalid
    @test_throws ArgumentError StatsBase.fit(model, X, y, groups)
    model.decomposition = :woodbury
    w = StatsBase.fit(model, X, y, groups)
    @test_throws ArgumentError fit!(w, [-0.1, 1.0])
    @test_throws ArgumentError fit!(w, [0.0, 1.0])
    @test w.λs == [1.0, 1.0]
end

@testset "Current MLJ and Woodbury integration" begin
    rng = MersenneTwister(42)
    for (n, ps) in [(40, [5, 7]), (20, [45, 55])]
        X = randn(rng, n, sum(ps))
        y = randn(rng, n)
        Xnew = randn(rng, 5, sum(ps))
        groups = GroupedFeatures(ps)
        λs = [0.3, 1.2]
        β = (X'X / n + Diagonal(group_expand(groups, λs))) \ (X'y / n)
        # Exercise the matrix-backed table path used by the reproduction scripts.
        table = Tables.table(X)
        for decomposition in (:cholesky, :woodbury)
            model = MultiGroupRidgeRegressor(;
                groups, λs, decomposition, center = false, scale = false,
            )
            mach = machine(model, table, y)
            fit!(mach; verbosity = 0)
            @test predict(mach, Tables.table(Xnew)) ≈ Xnew * β
            @test MLJ.matrix(MLJ.selectrows(table, 2:4)) == X[2:4, :]

            # Refitting selected rows exercises the table interface used in CV.
            fit!(mach; rows = 1:(n - 1), verbosity = 0)
            Xtrain = X[1:(n - 1), :]
            βtrain = (Xtrain'Xtrain / (n - 1) +
                      Diagonal(group_expand(groups, λs))) \ (Xtrain'y[1:(n - 1)] / (n - 1))
            @test predict(mach, Tables.table(Xnew)) ≈ Xnew * βtrain

            sigma = LooSigmaRidgeRegressor(;
                groups, decomposition, tuning = DefaultTuning(resolution = 7),
            )
            sigma_mach = machine(sigma, table, y)
            fit!(sigma_mach; verbosity = 0)
            @test all(isfinite, predict(sigma_mach, Tables.table(Xnew)))
            sigma_report = report(sigma_mach)
            @test sigma_report.best_loo == minimum(sigma_report.loos)
            @test length(sigma_report.best_λs) == length(ps)
        end

        tuned = TunedRidgeRegressor(;
            ridge = SingleGroupRidgeRegressor(center = false, scale = false),
            tuning = DefaultTuning(resolution = 3),
            resampling = CV(nfolds = 3),
        )
        tuned_mach = machine(tuned, table, y)
        fit!(tuned_mach; verbosity = 0)
        @test report(tuned_mach).best_param > 0
        @test all(isfinite, predict(tuned_mach, Tables.table(Xnew)))
    end
end

@testset "Wide matrix table row selection" begin
    X = reshape(collect(1.0:7200.0), 12, 600)
    names = [Symbol("feature_", j) for j in axes(X, 2)]
    table = MLJ.table(X; names)
    @test MLJ.selectrows(table, :) === table
    @test MLJ.matrix(MLJ.selectrows(table, 3)) == X[3:3, :]
    for rows in (2:5, [7, 1, 7], Int[], iseven.(1:12))
        selected = MLJ.selectrows(table, rows)
        @test selected isa Tables.MatrixTable
        @test MLJ.matrix(selected) == X[rows, :]
        @test collect(Tables.columnnames(selected)) == names
    end
end

@testset "MLJ updates after changing a model" begin
    rng = MersenneTwister(102)
    X = MLJ.table(randn(rng, 30, 8))
    y = randn(rng, 30) .+ 4
    groups = GroupedFeatures([3, 5])
    ridge = SingleGroupRidgeRegressor(; groups, scale=false)
    mach = machine(ridge, X, y)
    fit!(mach; verbosity=0)
    workspace = mach.cache
    ridge.λ = 2.0
    fit!(mach; verbosity=0)
    @test mach.cache === workspace
    ridge.center = false
    fit!(mach; verbosity=0)
    fresh = machine(deepcopy(ridge), X, y)
    fit!(fresh; verbosity=0)
    @test predict(mach) ≈ predict(fresh)

    sigma = SigmaRidgeRegressor(; groups, init_model=ridge, center=false, scale=false)
    mach = machine(sigma, X, y)
    fit!(mach; verbosity=0)
    mom = mach.cache.mom
    sigma.σ = 0.5
    fit!(mach; verbosity=0)
    @test mach.cache.mom === mom
    sigma.init_model.λ = 0.3
    fit!(mach; verbosity=0)
    fresh = machine(deepcopy(sigma), X, y)
    fit!(fresh; verbosity=0)
    @test mach.cache.mom.M_squared ≈ fresh.cache.mom.M_squared
    @test predict(mach) ≈ predict(fresh)

    loo = LooRidgeRegressor(; tuning=DefaultTuning(resolution=5))
    mach = machine(loo, X, y)
    fit!(mach; verbosity=0)
    loo.tuning = DefaultTuning(resolution=6)
    fit!(mach; verbosity=0)
    @test length(report(mach).loos) == 6
end

@testset "Constant features and responses" begin
    rng = MersenneTwister(6)
    X = randn(rng, 30, 4)
    y = randn(rng, 30)
    table = MLJ.table([ones(30) X])
    for decomposition in (:cholesky, :woodbury)
        model = SingleGroupRidgeRegressor(; decomposition)
        full = machine(model, table, y)
        reduced = machine(deepcopy(model), MLJ.table(X), y)
        fit!(full; verbosity=0)
        fit!(reduced; verbosity=0)
        @test predict(full) ≈ predict(reduced)

        model = LooSigmaRidgeRegressor(; groups=GroupedFeatures([1, 4]), decomposition,
                                       tuning=DefaultTuning(resolution=5))
        mach = machine(model, table, y)
        fit!(mach; verbosity=0)
        @test all(isfinite, report(mach).loos)
        @test report(mach).best_λs[1] == Inf
        constant = machine(deepcopy(model), table, fill(3.0, 30))
        fit!(constant; verbosity=0)
        @test predict(constant) == fill(3.0, 30)
        @test report(constant).best_loo == 0
    end
end
