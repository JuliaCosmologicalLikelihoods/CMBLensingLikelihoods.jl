# Pre-binning reference

`prebin_reference.txt` was generated before enabling the prepared implementation,
using the original multipole-space evaluator at commit
`5f07cea515bfc8adcee48c6aa885cf6d563912c8`, Julia 1.12.6 and one BLAS thread.
The `cmblensing_data` artifact tree is
`65d98740290a3d82fbcd37696fadda9595cadbad`.

Inputs are deterministically reconstructed by `test/prebin_inputs.jl`: fiducial
spectra, smooth independent perturbations, and alternating-multipole perturbations.
All include BB; arrays extend beyond the likelihood's supported multipoles.
Each case covers all eight correction-switch combinations and both ACT
calibration options. Rows contain the case, switch bitmask, calibration flag,
35 bandpowers, loglike and chi2, as described by the text header.

The original generator is `benchmark/freeze_reference.jl`. It refuses to
overwrite an existing fixture. Normal package tests consume this saved reference
unconditionally, and also compare derivatives against the original evaluator.
