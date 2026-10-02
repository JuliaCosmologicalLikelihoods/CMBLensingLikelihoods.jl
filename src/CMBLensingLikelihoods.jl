"""
    CMBLensingLikelihoods

Native Julia implementation of CMB lensing likelihoods for cosmological parameter estimation.

Supported likelihoods:
- `ACTPlanckSPTLensing` — ACT DR6 + Planck NPIPE + SPT-3G baseline lensing likelihood.
"""
module CMBLensingLikelihoods

using LinearAlgebra
using NPZ
using Artifacts

# Include the lensing implementation
include("lensing.jl")
include("prepared.jl")

# Ref for pre-loaded baseline lensing likelihood
const ACT_PLANCK_SPT_LENSING = Ref{ACTPlanckSPTLensing}()

function __init__()
    dir = joinpath(artifact"cmblensing_data", "act_planck_spt3g_lensing_data")
    ACT_PLANCK_SPT_LENSING[] = ACTPlanckSPTLensing(joinpath(dir, "act_planck_spt3g_lensing", "actplanckspt3g_baseline"))
end

# Default constructor accessing the pre-loaded instance
function ACTPlanckSPTLensing(; load_corrections::Bool=false)
    if !load_corrections
        return ACT_PLANCK_SPT_LENSING[]
    else
        dir = joinpath(artifact"cmblensing_data", "act_planck_spt3g_lensing_data")
        return ACTPlanckSPTLensing(joinpath(dir, "act_planck_spt3g_lensing", "actplanckspt3g_baseline"); load_corrections=true)
    end
end

# Exports
export ACTPlanckSPTLensing
export PreparedLensingLikelihood, prepare_likelihood
export loglike, chi2, build_model_vector, pp_to_kk

end # module CMBLensingLikelihoods
