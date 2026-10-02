# CMBLensingLikelihoods.jl

[![CI](https://github.com/JuliaCosmologicalLikelihoods/CMBLensingLikelihoods.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaCosmologicalLikelihoods/CMBLensingLikelihoods.jl/actions/workflows/CI.yml)
[![ColPrac: Contributor's Guide](https://img.shields.io/badge/ColPrac-Contributor's%20Guide-blueviolet)](https://github.com/SciML/ColPrac)

Native Julia implementation of CMB lensing likelihoods for cosmological parameter estimation.

## Features

- **ACT DR6 + Planck NPIPE + SPT-3G Lensing:** Joint likelihood combining ACT, Planck, and SPT-3G baseline lensing data.
- **Dynamic CMB Corrections:** Supports dynamic CMB corrections (evaluating lensing normalization $A_L$ and $N_1$ bias updates on the fly from primary CMB spectra) or baseline lensing-only mode.
- **Fully Differentiable:** Compatible with modern AD backends including Zygote, Mooncake, ForwardDiff, and FiniteDiff.
- **Reactant & Enzyme Ready:** Includes built-in package extensions to leverage Reactant (XLA-backed compilation and GPU/TPU execution) and Enzyme for high-performance AD.

## Installation

To install the package, run the following command in the Julia REPL:

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaCosmologicalLikelihoods/CMBLensingLikelihoods.jl")
```

## Quick Start

### 1. Baseline Lensing-only Likelihood
Evaluate the baseline joint lensing likelihood (ACT + Planck + SPT-3G) on a theory lensing potential spectrum ($C_\ell^{\phi\phi}$):

```julia
using CMBLensingLikelihoods

# Initialize the baseline likelihood
like = ACTPlanckSPTLensing()

# Define multi-poles and cl_pp theory spectrum
ell = 0:4000
cl_pp = [l <= 1 ? 0.0 : 1e-7 * (l + 1)^(-2) for l in ell]

# Compute log-likelihood
lnL = loglike(like, cl_pp)
```

### 2. Lensing Likelihood with Active CMB Corrections
If you are varying primary CMB power spectra, load the likelihood with corrections to update normalization and reconstruction bias on the fly:

```julia
using CMBLensingLikelihoods

# Initialize the likelihood with active CMB corrections
like_corr = ACTPlanckSPTLensing(load_corrections=true)

# Provide cl_pp (lensing) and primary spectra (cl_tt, cl_ee, cl_te, cl_bb)
ell = 0:4000
cl_pp = [l <= 1 ? 0.0 : 1e-7 * (l + 1)^(-2) for l in ell]
cl_tt = [l <= 1 ? 0.0 : 2000.0 * exp(-(l - 200.0)^2 / 20000.0) for l in ell]
cl_ee = [l <= 1 ? 0.0 : 0.05 * exp(-(l - 200.0)^2 / 20000.0) for l in ell]
cl_te = [l <= 1 ? 0.0 : 100.0 * exp(-(l - 300.0)^2 / 25000.0) for l in ell]
cl_bb = zeros(4001)

# Compute joint corrected lensing log-likelihood
lnL = loglike(like_corr, cl_pp, cl_tt, cl_ee, cl_te, cl_bb)
```

### 3. Pre-binned evaluation for repeated inference

Prepare the fixed response matrices once, then use the same spectrum API:

```julia
original = ACTPlanckSPTLensing(load_corrections=true)
prepared = prepare_likelihood(original; act_calib=false,
    do_norm_corr=true, do_N1kk_corr=true, do_N1cmb_corr=true)

lnL = loglike(prepared, cl_pp, cl_tt, cl_ee, cl_te, cl_bb)
bandpowers = build_model_vector(prepared, cl_pp, cl_tt, cl_ee, cl_te, cl_bb)
```

Preparation contracts the full correction matrices into the ACT/Planck bins.
This is an algebraic rearrangement, not an approximation to the spectra or
covariance. The original likelihood and its runtime keyword API are unchanged.
The prepared object binds the correction options at construction: create another
object to change them. The ACT calibration factor is still evaluated from each
input TT spectrum when enabled, and remains differentiable.

The prepared object owns small copies of its data and does not retain the full
correction matrices. Treat its arrays as read-only; evaluations use no shared
mutable workspace. The original object can be released when full multipole-space
corrections are no longer needed. Omitting any primary spectrum retains the
original baseline-only fallback. Inputs remain raw `C_ell` beginning at ell=0.

### 4. Automatic Differentiation

You can compute gradients of the lensing likelihoods using any supported Julia AD backend:

```julia
using DifferentiationInterface
using Zygote
using Mooncake

# Wrap the likelihood computation in a function of parameters
function f_lens(p)
    cl_pp_scaled = cl_pp .* p[1]
    return chi2(like, cl_pp_scaled)
end

p_val = [1.0]

# Compute gradient using Zygote
g_zygote = DifferentiationInterface.gradient(f_lens, AutoZygote(), p_val)

# Compute gradient using Mooncake
g_mooncake = DifferentiationInterface.gradient(f_lens, AutoMooncake(), p_val)
```

For hardware-accelerated JIT compilation and differentiation:

```julia
using Reactant
using Enzyme

# Compile gradient calculation using Enzyme on XLA
p_reactant = Reactant.to_rarray((p_val...,); track_numbers=true)
g_enzyme = Reactant.compile(p -> Enzyme.gradient(Reverse, f_lens, p)[1], (p_reactant,))

# Evaluate compiled gradient on XLA
grad = g_enzyme(p_reactant)
```

## License

This project is licensed under the MIT License.
