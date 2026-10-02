using Test
using CMBLensingLikelihoods
using LinearAlgebra
using DifferentiationInterface
import ForwardDiff
import FiniteDiff
using Reactant
using Enzyme
using Artifacts
using Zygote
using Mooncake

const HAVE_CORRECTIONS = begin
    artifacts_toml = joinpath(pkgdir(CMBLensingLikelihoods), "Artifacts.toml")
    meta = Artifacts.artifact_meta("cmblensing_data", artifacts_toml)
    art_path = Artifacts.artifact_path(Base.SHA1(meta["git-tree-sha1"]))
    isdir(joinpath(art_path, "act_planck_spt3g_lensing_data", "like_corrs"))
end

# Lensing tests setup
const GLOBAL_LIKE_LENS = ACTPlanckSPTLensing()
const GLOBAL_ELL_LENS = 0:4000
const GLOBAL_CL_PP_BASE = [l <= 1 ? 0.0 : 1e-2 / ((l + 10.0) * (l + 11.0))^3 for l in GLOBAL_ELL_LENS]

function f_lens_global(p)
    cl_pp = GLOBAL_CL_PP_BASE .* p[1]
    return chi2(GLOBAL_LIKE_LENS, cl_pp)
end

function f_lens_global_tuple(p)
    cl_pp = GLOBAL_CL_PP_BASE .* p[1]
    return chi2(GLOBAL_LIKE_LENS, cl_pp)
end

# Lensing with corrections
const GLOBAL_LIKE_LENS_CORR = HAVE_CORRECTIONS ? ACTPlanckSPTLensing(load_corrections=true) : nothing
const GLOBAL_CL_TT_LENS = [l <= 1 ? 0.0 : 2000.0 * exp(-(l - 200.0)^2 / 20000.0) for l in GLOBAL_ELL_LENS]
const GLOBAL_CL_EE_LENS = [l <= 1 ? 0.0 : 0.05 * exp(-(l - 200.0)^2 / 20000.0) for l in GLOBAL_ELL_LENS]
const GLOBAL_CL_TE_LENS = [l <= 1 ? 0.0 : 100.0 * exp(-(l - 300.0)^2 / 25000.0) for l in GLOBAL_ELL_LENS]
const GLOBAL_CL_BB_LENS = zeros(4001)

function f_lens_corr_global(p)
    cl_pp = GLOBAL_CL_PP_BASE .* p[1]
    cl_tt = GLOBAL_CL_TT_LENS .* p[2]
    cl_ee = GLOBAL_CL_EE_LENS .* p[3]
    cl_te = GLOBAL_CL_TE_LENS .* p[4]
    return chi2(GLOBAL_LIKE_LENS_CORR, cl_pp, cl_tt, cl_ee, cl_te, GLOBAL_CL_BB_LENS)
end

function f_lens_corr_global_tuple(p)
    cl_pp = GLOBAL_CL_PP_BASE .* p[1]
    cl_tt = GLOBAL_CL_TT_LENS .* p[2]
    cl_ee = GLOBAL_CL_EE_LENS .* p[3]
    cl_te = GLOBAL_CL_TE_LENS .* p[4]
    return chi2(GLOBAL_LIKE_LENS_CORR, cl_pp, cl_tt, cl_ee, cl_te, GLOBAL_CL_BB_LENS)
end

function f_lens_corr_calib_global(p)
    cl_pp = GLOBAL_CL_PP_BASE .* p[1]
    cl_tt = GLOBAL_CL_TT_LENS .* p[2]
    cl_ee = GLOBAL_CL_EE_LENS .* p[3]
    cl_te = GLOBAL_CL_TE_LENS .* p[4]
    return chi2(GLOBAL_LIKE_LENS_CORR, cl_pp, cl_tt, cl_ee, cl_te, GLOBAL_CL_BB_LENS; act_calib=true)
end

include("prepared.jl")
test_prepared(GLOBAL_LIKE_LENS_CORR)
include("prepared_backends.jl")

@testset "CMBLensingLikelihoods Tests" begin

    @testset "Lensing baseline tests" begin
        like_lens = ACTPlanckSPTLensing()
        ell_lens = 0:4000
        cl_pp_lens = [l <= 1 ? 0.0 : 1e-2 / ((l + 10.0) * (l + 11.0))^3 for l in ell_lens]
        
        # Binned model vector values (Reference values computed from act_planck_spt3g_lensing_data v1.2)
        model_lens = build_model_vector(like_lens, cl_pp_lens)
        @test length(model_lens) == 35
        @test model_lens[1] ≈ 3.1687243127420143e-7 rtol=1e-5
        @test model_lens[11] ≈ 4.808818991375343e-7 rtol=1e-5
        
        # Log-likelihood
        @test loglike(like_lens, cl_pp_lens) ≈ -633.9905733558604 rtol=1e-5
        # chi2
        @test chi2(like_lens, cl_pp_lens) ≈ 1267.9811467117208 rtol=1e-5
    end

    @testset "Lensing with active CMB corrections" begin
        if HAVE_CORRECTIONS
            like_lens_corr = ACTPlanckSPTLensing(load_corrections=true)
            ell_lens = 0:4000
            cl_pp_lens = [l <= 1 ? 0.0 : 1e-2 / ((l + 10.0) * (l + 11.0))^3 for l in ell_lens]
            cl_tt_lens = [l <= 1 ? 0.0 : 2000.0 * exp(-(l - 200.0)^2 / 20000.0) for l in ell_lens]
            cl_ee_lens = [l <= 1 ? 0.0 : 0.05 * exp(-(l - 200.0)^2 / 20000.0) for l in ell_lens]
            cl_te_lens = [l <= 1 ? 0.0 : 100.0 * exp(-(l - 300.0)^2 / 25000.0) for l in ell_lens]
            cl_bb_lens = zeros(length(ell_lens))

            # Reference values computed from act_planck_spt3g_lensing_data v1.2
            model_lens_corr = build_model_vector(like_lens_corr, cl_pp_lens, cl_tt_lens, cl_ee_lens, cl_te_lens, cl_bb_lens)
            @test length(model_lens_corr) == 35
            @test model_lens_corr[1] ≈ 2.565729356179461e-6 rtol=1e-5
            @test model_lens_corr[11] ≈ 2.7180458374653162e-5 rtol=1e-5
            @test loglike(like_lens_corr, cl_pp_lens, cl_tt_lens, cl_ee_lens, cl_te_lens, cl_bb_lens) ≈ -3.1135434299183875e7 rtol=1e-5
            @test chi2(like_lens_corr, cl_pp_lens, cl_tt_lens, cl_ee_lens, cl_te_lens, cl_bb_lens) ≈ 6.227086859836775e7 rtol=1e-5
        else
            @info "Skipping active corrections tests (data not available)"
        end
    end

    @testset "Lensing AD, Reactant, and Enzyme" begin
        p_val = [1.0]

        # 1. Differentiation using DifferentiationInterface (ForwardDiff vs FiniteDiff)
        g_fd = DifferentiationInterface.gradient(f_lens_global, AutoForwardDiff(), p_val)
        g_num = DifferentiationInterface.gradient(f_lens_global, AutoFiniteDiff(), p_val)
        @test all(isfinite, g_fd)
        @test g_fd ≈ g_num rtol=1e-3 atol=1e-3

        # Zygote AD test
        @testset "Zygote AD" begin
            g_zygote = DifferentiationInterface.gradient(f_lens_global, AutoZygote(), p_val)
            @test all(isfinite, g_zygote)
            @test g_zygote ≈ g_fd rtol=1e-3 atol=1e-3
        end

        # Mooncake AD test
        @testset "Mooncake AD" begin
            g_mooncake = DifferentiationInterface.gradient(f_lens_global, AutoMooncake(), p_val)
            @test all(isfinite, g_mooncake)
            @test g_mooncake ≈ g_fd rtol=1e-3 atol=1e-3
        end

        # 2. Reactant compilation
        compiled_lens = Reactant.compile(f_lens_global_tuple, (p_val,))
        @test compiled_lens(p_val) ≈ f_lens_global(p_val)

        # 3. Reactant + Enzyme differentiation
        p_reactant = Reactant.to_rarray((p_val...,); track_numbers=true)
        g_enzyme_reactant = Reactant.compile(p -> Enzyme.gradient(Reverse, f_lens_global_tuple, p)[1], (p_reactant,))
        reactant_grad = g_enzyme_reactant(p_reactant)
        reactant_grad_vec = Float64[Float64(g) for g in reactant_grad]
        @test reactant_grad_vec ≈ g_fd rtol=1e-4 atol=1e-4
    end

    if HAVE_CORRECTIONS
        @testset "Lensing with Corrections AD, Reactant, and Enzyme" begin
            p_val = [1.0, 1.0, 1.0, 1.0]

            # 1. Differentiation using DifferentiationInterface (ForwardDiff vs FiniteDiff)
            g_fd = DifferentiationInterface.gradient(f_lens_corr_global, AutoForwardDiff(), p_val)
            g_num = DifferentiationInterface.gradient(f_lens_corr_global, AutoFiniteDiff(), p_val)
            @test all(isfinite, g_fd)
            @test g_fd ≈ g_num rtol=1e-3 atol=1e-3

            # Zygote AD test
            @testset "Zygote AD" begin
                g_zygote = DifferentiationInterface.gradient(f_lens_corr_global, AutoZygote(), p_val)
                @test all(isfinite, g_zygote)
                @test g_zygote ≈ g_fd rtol=1e-3 atol=1e-3
            end

            # Mooncake AD test
            @testset "Mooncake AD" begin
                g_mooncake = DifferentiationInterface.gradient(f_lens_corr_global, AutoMooncake(), p_val)
                @test all(isfinite, g_mooncake)
                @test g_mooncake ≈ g_fd rtol=1e-3 atol=1e-3
            end

            @testset "Active calibration (act_calib=true) AD" begin
                g_calib_fd = DifferentiationInterface.gradient(f_lens_corr_calib_global, AutoForwardDiff(), p_val)
                g_calib_num = DifferentiationInterface.gradient(f_lens_corr_calib_global, AutoFiniteDiff(), p_val)
                @test all(isfinite, g_calib_fd)
                @test g_calib_fd ≈ g_calib_num rtol=1e-3 atol=1e-3
                
                g_calib_zygote = DifferentiationInterface.gradient(f_lens_corr_calib_global, AutoZygote(), p_val)
                @test g_calib_zygote ≈ g_calib_fd rtol=1e-3 atol=1e-3
            end

            # 2. Reactant compilation
            p_reactant = Reactant.to_rarray((p_val...,); track_numbers=true)
            compiled_lens = Reactant.compile(f_lens_corr_global_tuple, (p_reactant,))
            @test compiled_lens(p_reactant) ≈ f_lens_corr_global(p_val)

            # 3. Reactant + Enzyme differentiation
            g_enzyme_reactant = Reactant.compile(p -> Enzyme.gradient(Reverse, f_lens_corr_global_tuple, p)[1], (p_reactant,))
            reactant_grad = g_enzyme_reactant(p_reactant)
            reactant_grad_vec = Float64[Float64(g) for g in reactant_grad]
            @test reactant_grad_vec ≈ g_fd rtol=1e-4 atol=1e-4
        end
    end
end
