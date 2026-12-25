# Results of the paper

Estimates of every method on the same archived test maps
([Zenodo 25252749](https://doi.org/10.5281/zenodo.25252749), 1000 maps per configuration), so that all the
comparisons are paired.

| Path | Content | Written by |
|------|---------|------------|
| `networks/*_pred.npz` | estimates of a network for the test maps and true values: `test_pred` and `test_true` | `train.py` |
| `networks/*.json` | settings, `history` with [epoch, training loss, validation error in %, learning rate], test errors | `train.py` |
| `exact/exact_*` | exact posterior: `truth`, `mean`, `sd`, `med` (minimizes the fractional error), `mode` | `exact_posterior.py` |
| `nmt/nmt_*` | pseudo-spectrum fits: `standard`, `lnVar` (the same with parameter-dependent errors), `calibrated` | `pseudo_spectrum_fits.py` |
| `nmt/ratios_*.json` | exact over assumed rms and mean of the bandpowers, for three peaks | `pseudo_spectrum_fits.py --ratios_only` |
| `dynamic_range.json` | exact error against noise, and Fisher information by level of the spectrum | `dynamic_range.py` |
| `input_information.json` | best possible errors with only the coefficients up to l = 2 N_side = 32, and with a Gaussian likelihood for the spectra | `input_information.py` |
| `error_origin.json` | correlation of the errors of the networks with those of the optimum on noisy maps | `error_origin.py` |
| `rotations.json` | error of the networks, the same averaged over 8 orientations of each map, and share of the squared error that depends on the orientation | `rotations.py` |
| `summary.json` | every statistic quoted in the paper | `summarize.py` |

**Validation maps.** `train.py` also writes the estimates for the 10,000 validation maps, `val_pred` and `val_true`. To keep the
repository small these are only in `network_predictions.zip`, in the same Zenodo record as the test maps. No number of
the paper needs them, and `validate.py` checks them if they are there.

**Names of the networks:** `t{test}_{network}_{protocol}_fsky{f_sky}_noise{rms}_seed{seed}`, with `_nside32` before the seed for the
trainings at N_side = 32, and in the names of their exact posteriors. The networks are `spectral`,
`general`, `nnhealpix`, and `regression`; the protocols `fresh`, `long`, `stored`, and `kt19`
(see `train.py`).

**Names of the references:** `K{n}` is the number of Chebyshev nodes for each parameter, and `reg{x}` the rms of the
regularizing noise. The summary uses the largest K; the smaller ones document the convergence. `apo5` is the
apodization in degrees, and `coupled` marks the forward-modeled fit to coupled pseudo-spectra.

**Noise** is the rms of white noise for each pixel. In Tests 2 and 3 it is added to the archived noiseless maps by
`benchmark.maps.add_test_noise`, always with the same seed.

**Checks.** `python paper/validate.py --test_sets $TS` verifies every file here and the archived maps: statistics of the
harmonic coefficients, calibration of the exact posteriors, settings and learning rates of every training, and that no
estimator is better than the exact posterior. `--skip_maps` leaves out the maps and takes seconds. `--complete` also requires
all the runs of the paper.
