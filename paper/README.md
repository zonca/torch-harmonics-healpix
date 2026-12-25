# Code of the paper

How close do convolutional networks on the sphere get to the best possible estimate of cosmological
parameters? This directory trains the networks on simulated maps of the cosmic microwave background, and compares
them with the exact posterior on the same test maps. It contains everything behind *Spectral and pixel-space
convolutional networks for CMB parameter estimation on HEALPix maps* (in preparation).

## The benchmark

The three tests of Krachmalnicoff & Tomasi (2019, KT19,
[arXiv:1902.04083](https://arxiv.org/abs/1902.04083)), at N_side = 16. One case of Test 2, f_sky = 0.1 without noise, is repeated at
N_side = 32 (`--nside 32`), with all the multipoles of the spectra doubled:

| Test | Maps | Parameters | Sky and noise |
|---|---|---|---|
| 1 | T | peak of the spectrum, ℓ_p | full sky; σ_n = 0, 5, 10, 15 |
| 2 | Q, U | peaks of the E and B spectra | f_sky = 1, 0.5, 0.2, 0.1, 0.05; also σ_n = 1 and 5 at f_sky = 1 and 0.1 |
| 3 | Q, U | optical depth τ | full sky without noise; f_sky = 0.5 with σ_n = 0.2 μK |

| Method | Name in the files | What it is | Script |
|---|---|---|---|
| Exact posterior | `exact` | Gaussian likelihood of the pixels, for any mask and noise. No estimator has a smaller mean squared error | `exact_posterior.py` |
| Forward-modeled fit | `calibrated` | fit to the pseudo-spectra with their exact mean and covariance | `pseudo_spectrum_fits.py` |
| Standard fit | `standard` | Gaussian fit to purified, deconvolved bandpowers | `pseudo_spectrum_fits.py` |
| Spectrum regression | `regression` | small network on the pseudo-spectra | `train.py` |
| SpectralCNN | `spectral` | the network of the library | `train.py` |
| SpectralCNN, general filters | `general` | the same with `isotropic=False`, as a control | `train.py` |
| NNhealpix | `nnhealpix` | re-implementation of the pixel-space network of KT19 | `train.py` |

Each network is trained in up to four ways: `fresh` draws new maps at every epoch, `long` does the same for twice as many
epochs, `stored` uses the same 10^5 maps at every epoch, and `kt19` is the protocol of KT19. There are three seeds for each case, and for `long` at least one. The docstring of `train.py` has the details.

## Reproducing the results

```bash
pip install -e ".[paper,test]"     # from the root of the repository
```

The pseudo-spectrum fits also need [NaMaster](https://github.com/LSSTDESC/NaMaster), from conda-forge. The test
maps are on Zenodo, [10.5281/zenodo.25252749](https://doi.org/10.5281/zenodo.25252749). With their directory in `$TS`,
from the root of the repository:

```bash
R=paper/results
# reference estimators, here for Test 2 on 10% of the sky (CPU, minutes)
python paper/exact_posterior.py --test 2 --f_sky 0.1 --K 32 --test_sets $TS --outdir $R/exact
python paper/pseudo_spectrum_fits.py --f_sky 0.1 --K 20 --coupled --test_sets $TS --outdir $R/nmt
python paper/pseudo_spectrum_fits.py --f_sky 0.1 --ratios_only --test_sets $TS --outdir $R/nmt
# one training; it resumes if interrupted
python paper/train.py --test 2 --arch spectral --protocol fresh --f_sky 0.1 --seed 42 --test_sets $TS --outdir $R/networks
# the arguments of all the trainings
python paper/run_list.py gpu
python paper/run_list.py cpu
python paper/run_list.py nside32
# where the errors come from
python paper/dynamic_range.py --out $R/dynamic_range.json
python paper/input_information.py --test_sets $TS
python paper/error_origin.py --test_sets $TS
python paper/rotations.py --test_sets $TS --weights $R/networks
# collect and check everything
python paper/summarize.py
python paper/validate.py --test_sets $TS --complete
```

`slurm/` has the jobs of the trainings and of the exact posteriors, for the Popeye cluster at the San Diego Supercomputer Center. `make_test_sets.py` made the test
maps, and can check that the code still reproduces them. Figures and tables are made in the repository of the paper from
[`results/`](results/README.md).

## Files

| File | Content |
|---|---|
| `benchmark/maps.py` | parameters, spectra, masks, and maps of the three tests |
| `benchmark/basis.py` | harmonics at the pixels as dense matrices, for the exact likelihood |
| `benchmark/networks.py` | NNhealpix and the spectrum regression |
| `make_test_sets.py`, [`TEST_SETS.md`](TEST_SETS.md) | the archived test sets, and their description |
| `train.py`, `run_list.py` | trainings, and the list of them |
| `exact_posterior.py`, `pseudo_spectrum_fits.py` | estimators without training |
| `input_information.py` | the best error possible with all the multipoles, with those up to 2 N_side, and with the spectra |
| `error_origin.py` | what the networks miss, map by map |
| `rotations.py` | how much of the errors depends on the orientation of the sky |
| `dynamic_range.py` | role of the faint multipoles |
| `summarize.py` | statistics of all the estimators, in `results/summary.json` |
| `MODEL_CARD.md` | description of the trained networks, for Hugging Face |
| `validate.py` | checks of the maps and of all the results |

## Tests

```bash
pytest paper/tests
```

They take a few minutes, and use small test sets made with healpy. `test_validate.py` plants mistakes in maps and
results, and requires `validate.py` to find them. `test_pseudo_spectra.py` is skipped without NaMaster.
