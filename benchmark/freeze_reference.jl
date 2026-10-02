# Run against the UNMODIFIED evaluator before implementing the prepared path.
using CMBLensingLikelihoods, LinearAlgebra, BenchmarkTools, DifferentiationInterface
using ForwardDiff, Profile, Printf
include(joinpath(@__DIR__, "..", "test", "prebin_inputs.jl"))

function main(fixture, report)
    BLAS.set_num_threads(1)
    like = ACTPlanckSPTLensing(load_corrections=true)
    mkpath(dirname(fixture))
    ispath(fixture) && error("refusing to overwrite frozen fixture")
    open(fixture, "w") do io
        println(io, "# Original HEAD 5f07cea515bfc8adcee48c6aa885cf6d563912c8")
        println(io, "# case mask act_calib bandpowers[1:35] loglike chi2")
        for case in 1:3, mask in 0:7, calibration in (false, true)
            spectra = prebin_inputs(like, case)
            flags = prebin_flags(mask)
            m = build_model_vector(like, spectra...; flags..., act_calib=calibration)
            ll = loglike(like, spectra...; flags..., act_calib=calibration)
            c = chi2(like, spectra...; flags..., act_calib=calibration)
            println(io, join(vcat([case, mask, Int(calibration)], m, [ll, c]), " "))
        end
    end
    spectra = prebin_inputs(like, 2)
    f = p -> loglike(like, (spectra[i] .* p[i] for i in 1:5)...)
    p = ones(5)
    backend = AutoForwardDiff()
    prep = prepare_gradient(f, backend, p)
    gradient(f, prep, backend, p)
    forward = @benchmark $f($p) samples=5 evals=1
    grad = @benchmark gradient($f, $prep, $backend, $p) samples=5 evals=1
    Profile.clear()
    @profile for _ in 1:10
        gradient(f, prep, backend, p)
    end
    open(report, "w") do io
        println(io, "Original evaluator; one BLAS thread; five samples, compilation excluded")
        show(io, MIME("text/plain"), forward)
        println(io, "\nPrepared ForwardDiff gradient:")
        show(io, MIME("text/plain"), grad)
        println(io, "\nWarmed gradient profile:")
        Profile.print(io; format=:flat, sortedby=:count, mincount=5)
    end
    println("FROZEN_REFERENCE_OK")
end
main(ARGS...)
