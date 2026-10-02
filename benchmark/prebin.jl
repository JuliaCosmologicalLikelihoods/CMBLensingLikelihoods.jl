using CMBLensingLikelihoods, LinearAlgebra, BenchmarkTools, DifferentiationInterface
using ForwardDiff, TOML
include(joinpath(@__DIR__, "..", "test", "prebin_inputs.jl"))

function measure(like, spectra)
    p = [1.003, .994, 1.007, 1.011, .98]
    f = x -> loglike(like, (spectra[i] .* x[i] for i in 1:5)...)
    backend = AutoForwardDiff()
    prep = prepare_gradient(f, backend, p)
    g = gradient(f, prep, backend, p)
    primal = @benchmark $f($p) samples=5 evals=1
    derivative = @benchmark gradient($f, $prep, $backend, $p) samples=5 evals=1
    stats(t) = Dict("min_s" => minimum(t).time / 1e9, "median_s" => median(t).time / 1e9,
                    "bytes" => median(t).memory, "allocations" => median(t).allocs)
    return Dict("primal" => stats(primal), "gradient" => stats(derivative),
                "value" => f(p), "derivative" => g)
end

function main(output)
    BLAS.set_num_threads(1)
    original = ACTPlanckSPTLensing(load_corrections=true)
    spectra = prebin_inputs(original, 2)
    plan = prepare_likelihood(original)
    preparation = @benchmark prepare_likelihood($original) samples=3 evals=1
    old = measure(original, spectra)
    new = measure(plan, spectra)
    @assert isapprox(old["value"], new["value"]; rtol=1e-10, atol=1e-8)
    @assert isapprox(old["derivative"], new["derivative"]; rtol=1e-8, atol=1e-8)
    report = Dict("original" => old, "prepared" => new,
        "original_bytes" => Base.summarysize(original), "prepared_bytes" => Base.summarysize(plan),
        "preparation_min_s" => minimum(preparation).time / 1e9,
        "preparation_median_s" => median(preparation).time / 1e9,
        "julia" => string(VERSION), "blas_threads" => BLAS.get_num_threads())
    open(io -> TOML.print(io, report), output, "w")
    TOML.print(stdout, report)
end
main(ARGS[1])
