using SigmaRidgeRegression
using MLJ
using LinearAlgebra
using Random
using Test
import Tables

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
