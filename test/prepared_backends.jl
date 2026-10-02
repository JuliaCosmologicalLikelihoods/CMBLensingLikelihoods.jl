@testset "Prepared likelihood automatic reverse and compilation" begin
    like = GLOBAL_LIKE_LENS_CORR
    spectra = prebin_inputs(like, 2)
    p = [1.003, .994, 1.007, 1.011, .98]
    for calibration in (false, true)
        plan = prepare_likelihood(like; act_calib=calibration)
        f = x -> scaled_prepared_loglike(plan, spectra, x)
        # The actual new struct is an argument, not merely a captured constant.
        planr = Reactant.to_rarray(plan)
        spectrar = Reactant.to_rarray(spectra)
        pr = Reactant.to_rarray(Tuple(p); track_numbers=true)
        compiled = Reactant.@compile sync=true donated_args=:none scaled_prepared_loglike(planr, spectrar, pr)
        @test Float64(compiled(planr, spectrar, pr)) ≈ f(p) rtol=1e-9 atol=1e-8
        p2 = p .* [1.01, .99, 1.02, 1.03, .97]
        @test Float64(compiled(planr, spectrar, Reactant.to_rarray(Tuple(p2); track_numbers=true))) ≈ f(p2) rtol=1e-9 atol=1e-8
        plan2 = deepcopy(plan)
        plan2.data_vector[1] += 1e-9
        @test Float64(compiled(Reactant.to_rarray(plan2), spectrar, pr)) ≈ scaled_prepared_loglike(plan2, spectra, p) rtol=1e-9 atol=1e-8
        @test scaled_prepared_loglike(plan2, spectra, p) != f(p)
        fd = AutoForwardDiff()
        mc = AutoMooncake()
        expected = DifferentiationInterface.gradient(f, prepare_gradient(f, fd, p), fd, p)
        prep = prepare_gradient(f, mc, p)
        @test DifferentiationInterface.gradient(f, prep, mc, p) ≈ expected rtol=1e-8 atol=1e-8
        @test DifferentiationInterface.gradient(f, prep, mc, p) ≈ expected rtol=1e-8 atol=1e-8
    end
end
