"""
    PreparedLensingLikelihood

Small, pre-binned version of an `ACTPlanckSPTLensing` likelihood. Construct with
[`prepare_likelihood`](@ref). Correction options are fixed at preparation time;
the input spectra, including the ACT calibration factor, remain dynamic.

The arrays are owned by this object and must be treated as read-only. Evaluation
has no shared mutable workspace. The original full correction matrices are not
retained. Differentiation is supported with respect to spectra, not preparation.
"""
struct PreparedLensingLikelihood{D,C,B,F,K,R}
    data_vector::D
    cov_chol::C
    binmatrices::B
    fiducials::F
    kk_response::K
    cmb_response::R
    has_corrections::Bool
    act_calib::Bool
    do_N1kk_corr::Bool
    do_primary_corr::Bool
end

function _prepare_survey(like, B, is_planck, do_norm_corr, do_N1kk_corr, do_N1cmb_corr)
    suffix = is_planck ? "_planck" : ""
    K = do_N1kk_corr ? B * getfield(like, Symbol("dN1_kk", suffix)) : zeros(size(B, 1), 0)
    fAL = is_planck ? like.fAL_planck : like.fAL
    # B*diag(-2*k_fid*mask/fAL_safe), without constructing a dense diagonal.
    weighted_B = if do_norm_corr
        scale = -2 .* like.fiducial_cl_kk .* like.mask_l2 ./ (fAL .+ (fAL .== 0))
        B .* transpose(scale)
    else
        nothing
    end
    responses = map((:tt, :ee, :te, :bb)) do spectrum
        if !(do_N1cmb_corr || do_norm_corr)
            return zeros(size(B, 1), 0)
        end
        Q = do_N1cmb_corr ? B * getfield(like, Symbol("dN1_", spectrum, suffix)) : zeros(size(B))
        if do_norm_corr
            name = is_planck ? Symbol("dAL_dC_planck_", spectrum) : Symbol("dAL_dC_", spectrum)
            Q = Q + weighted_B * getfield(like, name)
        end
        return Q
    end
    return K, responses
end

"""
    prepare_likelihood(like::ACTPlanckSPTLensing; act_calib=false,
        do_norm_corr=true, do_N1kk_corr=true, do_N1cmb_corr=true)

Precontract the fixed correction matrices with the ACT/Planck binning matrices.
This is the same likelihood up to floating-point reassociation, not a spectral
approximation. The full 35-bandpower covariance and SPT baseline are preserved.

Pass the result to `build_model_vector`, `loglike` or `chi2` with the same raw
`C_ell` spectra as before. Keywords are bound here rather than at evaluation;
prepare another object to change them. As for the original likelihood, missing
any primary spectrum disables all corrections for that evaluation.
"""
function prepare_likelihood(like::ACTPlanckSPTLensing;
    act_calib::Bool=false, do_norm_corr::Bool=true,
    do_N1kk_corr::Bool=true, do_N1cmb_corr::Bool=true)
    B = (copy(like.binmat_act), copy(like.binmat_planck), copy(like.binmat_spt))
    fid = (kk=copy(like.fiducial_cl_kk), tt=copy(like.fiducial_cl_tt),
           ee=copy(like.fiducial_cl_ee), te=copy(like.fiducial_cl_te),
           bb=copy(like.fiducial_cl_bb))
    active = like.has_corrections
    Kact, Qact = _prepare_survey(like, B[1], false,
        active && do_norm_corr, active && do_N1kk_corr, active && do_N1cmb_corr)
    Kplanck, Qplanck = _prepare_survey(like, B[2], true,
        active && do_norm_corr, active && do_N1kk_corr, active && do_N1cmb_corr)
    return PreparedLensingLikelihood(copy(like.data_vector), copy(like.cov_chol),
        B, fid, (Kact, Kplanck), (Qact, Qplanck), active, act_calib,
        do_N1kk_corr, do_norm_corr || do_N1cmb_corr)
end

function _prepared_survey(B, K, Q, k, primary, fid, kk_correction, primary_correction, calibration)
    m = B * k
    if kk_correction
        m = m + K * (k .- fid.kk)
    end
    if primary_correction
        tt, ee, te, bb = primary
        # The common ACT denominator depends on TT, even for EE/TE/BB corrections.
        a = calibration ? sum(tt[1002:2000] ./ fid.tt[1002:2000]) / 999 : one(eltype(tt))
        m = m + Q[1] * (tt ./ a .- fid.tt)
        m = m + Q[2] * (ee ./ a .- fid.ee)
        m = m + Q[3] * (te ./ a .- fid.te)
        m = m + Q[4] * (bb ./ a .- fid.bb)
    end
    return m
end

function build_model_vector(like::PreparedLensingLikelihood,
    cl_pp, cl_tt=nothing, cl_ee=nothing, cl_te=nothing, cl_bb=nothing)
    k = pp_to_kk(cl_pp)
    k3000 = k[1:3000]
    spt = like.binmatrices[3] * k[1:3102]
    if like.has_corrections && !isnothing(cl_tt) && !isnothing(cl_ee) &&
       !isnothing(cl_te) && !isnothing(cl_bb)
        primary = (cl_tt[1:3000], cl_ee[1:3000], cl_te[1:3000], cl_bb[1:3000])
        act = _prepared_survey(like.binmatrices[1], like.kk_response[1], like.cmb_response[1],
            k3000, primary, like.fiducials, like.do_N1kk_corr, like.do_primary_corr, like.act_calib)
        planck = _prepared_survey(like.binmatrices[2], like.kk_response[2], like.cmb_response[2],
            k3000, primary, like.fiducials, like.do_N1kk_corr, like.do_primary_corr, false)
        return vcat(act, planck, spt)
    end
    return vcat(like.binmatrices[1] * k3000, like.binmatrices[2] * k3000, spt)
end

function loglike(like::PreparedLensingLikelihood,
    cl_pp, cl_tt=nothing, cl_ee=nothing, cl_te=nothing, cl_bb=nothing)
    model = build_model_vector(like, cl_pp, cl_tt, cl_ee, cl_te, cl_bb)
    return gaussian_loglike(like.cov_chol, like.data_vector, model)
end

function chi2(like::PreparedLensingLikelihood,
    cl_pp, cl_tt=nothing, cl_ee=nothing, cl_te=nothing, cl_bb=nothing)
    model = build_model_vector(like, cl_pp, cl_tt, cl_ee, cl_te, cl_bb)
    return gaussian_chi2(like.cov_chol, like.data_vector .- model)
end

function Base.show(io::IO, like::PreparedLensingLikelihood)
    print(io, "PreparedLensingLikelihood (", length(like.data_vector), " bandpowers, corrections=",
          like.has_corrections, ", act_calib=", like.act_calib, ")")
end
