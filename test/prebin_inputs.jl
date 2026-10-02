# Deterministic spectra, including nonzero BB and independently perturbed modes.
# Index 1 denotes ell=0. Unused high-ell entries deliberately remain present.
function prebin_inputs(like, case)
    n = 3205
    ell = 0:(n - 1)
    pp = [l <= 1 ? 0.0 : 1e-2 / ((l + 10.0) * (l + 11.0))^3 for l in ell]
    for l in 2:2999
        pp[l + 1] = 4 * like.fiducial_cl_kk[l + 1] / (l * (l + 1))^2
    end
    primary = map((like.fiducial_cl_tt, like.fiducial_cl_ee,
                   like.fiducial_cl_te, like.fiducial_cl_bb)) do fid
        vcat(fid, zeros(n - length(fid)))
    end
    spectra = (pp, primary...)
    if case != 1
        for (s, values) in enumerate(spectra), i in 3:length(values)
            wave = case == 2 ? sin(i / (13 + s) + s) : (iseven(i + s) ? 1.0 : -1.0)
            values[i] *= 1 + 0.01 * s * wave
        end
    end
    return spectra  # PP, TT, EE, TE, BB
end

prebin_flags(mask) = (do_norm_corr=!iszero(mask & 1),
    do_N1kk_corr=!iszero(mask & 2), do_N1cmb_corr=!iszero(mask & 4))
