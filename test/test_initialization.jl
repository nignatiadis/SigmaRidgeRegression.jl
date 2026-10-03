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
