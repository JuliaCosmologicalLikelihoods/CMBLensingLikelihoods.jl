module ReactantExt

using CMBLensingLikelihoods
using Reactant
using LinearAlgebra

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
