using SigmaRidgeRegression
using MLJ
import MLJModelInterface
using LinearAlgebra
using Random
using Test

@testset "Sigma ridge initialization" begin
    rng = MersenneTwister(73)
    n, p = 50, 8
    X = randn(rng, n, p)
    y = X * ones(p) + 0.1 * randn(rng, n)
    table = MLJ.table(X)
    groups = GroupedFeatures([3, 5])

    @testset "Moment equations with unequal initial penalties" begin
        λs = [0.15, 1.2]
        S = X'X / n
        M = (S + Diagonal(group_expand(groups, λs))) \ S
        # Distinct penalties make the off-diagonal blocks asymmetric.
        expected = [sum(abs2, M[g, h]) for g in (1:3, 4:8), h in (1:3, 4:8)]
        for predictor in (CholeskyRidgePredictor, WoodburyRidgePredictor)
            w = BasicGroupRidgeWorkspace(; X, Y=y, groups, XtXpΛ_chol=predictor(X))
            @test w.XtXpΛ_div_Xt ≈ (X'X + n * I) \ X'
            fit!(w, λs)
            @test MomentTunerSetup(w).M_squared ≈ expected
        end
    end

    @testset "Woodbury moments with an excluded group" begin
        wide = randn(rng, n, 250)
        gs = GroupedFeatures([35, 100, 115])
        model = MultiGroupRidgeRegressor(; groups=gs, λs=[0.1, Inf, 1.2])
        w = StatsBase.fit(model, wide, y, gs)
        M = w.XtXpΛ_div_Xt * wide
        blocks = [group_idx(gs, i) for i in 1:3]
        @test MomentTunerSetup(w).M_squared ≈ [sum(abs2, M[g,h]) for g in blocks, h in blocks]
    end

    @testset "Wrapped initializer workspace" begin
        # A sigma-ridge initializer returns a named-tuple cache containing its
        # workspace; ordinary ridge initializers return the workspace directly.
        init_model = SigmaRidgeRegressor(; groups, σ=0.1, center=false, scale=false)
        initial = machine(deepcopy(init_model), table, y)
        fit!(initial; verbosity=0)
        model = SigmaRidgeRegressor(; groups, σ=0.2, init_model,
                                   center=false, scale=false)
        mach = machine(model, table, y)
        fit!(mach; verbosity=0)

        # The wrapped initializer must agree with initializing at exactly the
        # same group penalties using a plain ridge model.
        ridge_init = MultiGroupRidgeRegressor(;
            groups, λs=copy(initial.cache.workspace.λs), center=false, scale=false,
        )
        reference = machine(SigmaRidgeRegressor(;
            groups, σ=0.2, init_model=ridge_init, center=false, scale=false,
        ), table, y)
        fit!(reference; verbosity=0)
        Xnew = randn(rng, 10, p)
        @test predict(mach, MLJ.table(Xnew)) ≈ predict(reference, MLJ.table(Xnew))
        @test all(isfinite, predict(mach, MLJ.table(Xnew)))
    end

    @testset "Mismatched initializer groups" begin
        for ps in ([8], [4, 4])
            init_model = SingleGroupRidgeRegressor(;
                groups=GroupedFeatures(ps), λ=1.0, center=false, scale=false,
            )
            model = SigmaRidgeRegressor(; groups, init_model, center=false, scale=false)
            @test_throws ArgumentError MLJModelInterface.fit(model, 0, table, y)
        end
    end
end
