using Test, CMBLensingLikelihoods, LinearAlgebra, DifferentiationInterface
import ForwardDiff
include("prebin_inputs.jl")

scaled_prepared_loglike(like, spectra, p) = loglike(like, (spectra[i] .* p[i] for i in 1:5)...)

function test_prepared(like=ACTPlanckSPTLensing(load_corrections=true))
    rows = [parse.(Float64, split(line)) for line in
        readlines(joinpath(@__DIR__, "fixtures", "prebin_reference.txt")) if !startswith(line, "#")]
    backend = AutoForwardDiff()
    @testset "Prepared lensing: frozen forward and AD references" begin
        @test length(rows) == 48
        for mask in 0:7, calibration in (false, true)
            flags = prebin_flags(mask)
            plan = prepare_likelihood(like; flags..., act_calib=calibration)
            @test Base.summarysize(plan) < 5_000_000
            @test plan.data_vector == like.data_vector
            @test Matrix(plan.cov_chol) == Matrix(like.cov_chol)
            for case in 1:3
                spectra = prebin_inputs(like, case)
                row = rows[(case - 1) * 16 + mask * 2 + Int(calibration) + 1]
                @test row[1:3] == [case, mask, Int(calibration)]
                @test (@inferred build_model_vector(plan, spectra...)) ≈ row[4:38] rtol=1e-10 atol=1e-16
                @test loglike(plan, spectra...) ≈ row[39] rtol=1e-10 atol=1e-8
                @test chi2(plan, spectra...) ≈ row[40] rtol=1e-10 atol=1e-8
            end
            spectra = prebin_inputs(like, 2)
            p = [1.003, .994, 1.007, 1.011, .98]
            old = x -> loglike(like, (spectra[i] .* x[i] for i in 1:5)...; flags..., act_calib=calibration)
            new = x -> scaled_prepared_loglike(plan, spectra, x)
            old_prep = prepare_gradient(old, backend, p)
            new_prep = prepare_gradient(new, backend, p)
            expected = DifferentiationInterface.gradient(old, old_prep, backend, p)
            actual = DifferentiationInterface.gradient(new, new_prep, backend, p)
            @test actual ≈ expected rtol=1e-8 atol=1e-8
            # Mixed primal/Dual inputs, particularly the shared TT denominator.
            old_tt = x -> loglike(like, spectra[1], spectra[2] .* x[1], spectra[3:5]...;
                                  flags..., act_calib=calibration)
            new_tt = x -> loglike(plan, spectra[1], spectra[2] .* x[1], spectra[3:5]...)
            t = [.993]
            @test DifferentiationInterface.gradient(new_tt, prepare_gradient(new_tt, backend, t), backend, t) ≈
                  DifferentiationInterface.gradient(old_tt, prepare_gradient(old_tt, backend, t), backend, t) rtol=1e-8 atol=1e-8
            # Repeated calls must neither mutate inputs nor retain mutable state.
            before = deepcopy(spectra)
            @test new(p) == new(p)
            @test spectra == before
        end
    end
    @testset "Prepared baseline and inactive corrections" begin
        spectra = prebin_inputs(like, 2)
        baseline = ACTPlanckSPTLensing()
        plain = prepare_likelihood(baseline)
        corrected = prepare_likelihood(like; act_calib=true)
        expected = build_model_vector(baseline, spectra[1])
        @test build_model_vector(plain, spectra...) ≈ expected
        @test build_model_vector(corrected, spectra[1]) ≈ expected
        for missing_index in 2:5
            partial = ntuple(i -> i == missing_index ? nothing : spectra[i], 5)
            @test build_model_vector(corrected, partial...) ≈ expected
        end
        disabled = prepare_likelihood(like; act_calib=true, do_norm_corr=false,
            do_N1kk_corr=false, do_N1cmb_corr=false)
        zero_tt = zero.(spectra[2])
        @test build_model_vector(disabled, spectra[1], zero_tt, spectra[3:5]...) ≈ expected
        f_tail = t -> loglike(corrected,
            (vcat(spectra[i][1:end-1], spectra[i][end] + t[i]) for i in 1:5)...)
        t = zeros(5)
        @test DifferentiationInterface.gradient(f_tail, prepare_gradient(f_tail, backend, t), backend, t) == zeros(5)
        # Preparation is a snapshot, not an alias to source binning/data arrays.
        @test corrected.data_vector !== like.data_vector
        @test corrected.binmatrices[1] !== like.binmat_act
        @test corrected.fiducials.tt !== like.fiducial_cl_tt
        @test corrected.cov_chol.factors !== like.cov_chol.factors
    end
end
