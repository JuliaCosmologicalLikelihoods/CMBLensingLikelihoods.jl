# Pre-binned likelihood benchmark

Use this persistent benchmark project, developed against the local package:

```sh
PKG=/absolute/path/to/CMBLensingLikelihoods.jl
julia --project="$PKG/benchmark" -e 'using Pkg; Pkg.develop(path=dirname(dirname(Base.active_project()))); Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --project="$PKG/benchmark" "$PKG/benchmark/prebin.jl" /absolute/path/to/report.toml
```

The benchmark compares original and prepared likelihoods in the same process,
using five independently scaled spectra and prepared ForwardDiff gradients.
It checks numerical agreement, excludes compilation and AD preparation from hot
timings, and reports minimum/median timings, allocations and retained object sizes.
Likelihood preparation is timed separately. These are likelihood-only CPU
measurements, not end-to-end cosmological-sampler timings or GPU benchmarks.

`freeze_reference.jl` generated the committed forward fixtures using the original
evaluator and captured the baseline profile. Do not regenerate those fixtures to
make a failing implementation pass.
