module ReactantExt

using CMBLensingLikelihoods
using Reactant
using LinearAlgebra

# A prepared likelihood can itself be a dynamic compiled argument. In that
# case Matrix(cov_chol) would attempt host materialization of a traced factor.
# Use the same whitening solve as the ordinary Julia evaluator instead.
function CMBLensingLikelihoods.gaussian_chi2(
    cov_chol::Cholesky{T,S}, δ::Reactant.TracedRArray{U,1}
) where {T,S<:Reactant.TracedRArray,U}
    y = cov_chol.L \ δ
    return dot(y, y)
end

# Overload gaussian_chi2 for Reactant tracked/concrete arrays to bypass Cholesky triangular solve
function CMBLensingLikelihoods.gaussian_chi2(cov_chol::Cholesky, δ::Reactant.TracedRArray{T, 1}) where T
    inv_C = inv(Matrix(cov_chol))
    return dot(δ, inv_C * δ)
end

function CMBLensingLikelihoods.gaussian_chi2(cov_chol::Cholesky, δ::Reactant.ConcreteRArray{T, 1}) where T
    inv_C = inv(Matrix(cov_chol))
    return dot(δ, inv_C * δ)
end

end # module
