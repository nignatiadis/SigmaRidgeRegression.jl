using SigmaRidgeRegression
using LinearAlgebra
using Test
using Distributions



tmp_block = BlockCovarianceDesign([IdentityCovarianceDesign(), IdentityCovarianceDesign(missing)], missing)


id = IdentityCovarianceDesign()
groups = GroupedFeatures([200;200])

@test set_groups(id, 400) == set_groups(id, groups)

instantiated_block = set_groups(tmp_block, groups)

bla = simulate_rotated_design(instantiated_block, 20)
@test size(bla) == (20,400)

instantiated_block.blocks[1]

spectrum(instantiated_block)
cov1 = SigmaRidgeRegression.UniformScalingCovarianceDesign(p=100, scaling=2.5)

@testset "Requested design distribution" begin
    # Undo the covariance transform: the innovations must retain the requested
    # two-point support, including when the design is generated block by block.
    innovations = DiscreteNonParametric([-1.0, 1.0], [0.5, 0.5])
    block = set_groups(BlockCovarianceDesign([AR1Design(), AR1Design()]),
                       GroupedFeatures([3, 5]))
    lower = Symmetric([1.0 0.0; 0.65 1.2], :L)
    for design in (IdentityCovarianceDesign(p=8), AR1Design(p=8), block, lower)
        X = simulate_rotated_design(design, 20; rotated_measure=innovations)
        Z = X / cholesky(Matrix(get_Σ(design))).U
        @test size(X) == (20, nfeatures(design))
        @test all(z -> isapprox(abs(z), 1.0), Z)
    end
end
