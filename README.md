# torch-harmonics-healpix

[![tests](https://github.com/zonca/torch-harmonics-healpix/actions/workflows/tests.yml/badge.svg)](https://github.com/zonca/torch-harmonics-healpix/actions/workflows/tests.yml)

How close do convolutional networks on the sphere get to the best possible estimate of
cosmological parameters? This repository trains two of them on simulated maps of the cosmic
microwave background and compares them, on the same test maps, with the exact likelihood.

It contains the code and the results of the paper *Spectral and pixel-space convolutional
networks for CMB parameter estimation on HEALPix maps* (in preparation), and uses
[torch-harmonics](https://github.com/NVIDIA/torch-harmonics) for the spherical harmonic
transforms.

## The benchmark

The three tests of Krachmalnicoff & Tomasi (2019, KT19), at N_side = 16:

| Test | Maps | Parameters | Sky and noise |
|---|---|---|---|
| 1 | T | peak of the spectrum, ℓ_p | full sky; σ_n = 0, 5, 10, 15 |
| 2 | Q, U | peaks of the E and B spectra | f_sky = 1, 0.5, 0.2, 0.1, 0.05; σ_n = 1 and 5 at f_sky = 1 and 0.1 |
| 3 | Q, U | optical depth τ | full sky, no noise |

| Method | Name in the files | What it is |
|---|---|---|
| Exact posterior | `exact` | Gaussian likelihood of the pixels, any mask and noise. No estimator has a smaller expected squared error |
| Forward-modeled fit | `calibrated` | fit to the pseudo-spectra with their exact mean and covariance |
| Standard fit | `v4b` | Gaussian fit to purified, deconvolved NaMaster bandpowers |
| Spectrum regression | `mlpcl` | small network on the pseudo-spectra |
| SpectralCNN | `spin2` (Tests 2, 3), `spectral` (Test 1) | convolutions in harmonic space; the input layer reads every pixel, with harmonics of spin 2 or 0 |
| NNhealpix | `nnhealpix` | re-implementation of the pixel-space network of KT19 |

Networks are trained on 10^5 stored maps, as in KT19 (`fixed`), or on a new realization of the
maps at every epoch (`fresh`), with three seeds each.

## Results

All the results are in [`results_v5/`](results_v5/README.md), with the errors of every method
in `summary.json`. The last trainings are still running.

## Installation

```bash
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install "torch==2.14.*" --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
uv pip install torch-harmonics==0.9.4
uv pip install -e ".[test,dev]"
```

The fits to the pseudo-spectra also need [NaMaster](https://github.com/LSSTDESC/NaMaster), from conda-forge.

## Reproducing the paper

The test maps are on Zenodo, [10.5281/zenodo.25252749](https://doi.org/10.5281/zenodo.25252749). With their directory in `$TS`:

```bash
# exact posterior, here for Test 2 on 10% of the sky (CPU, minutes)
python scripts/exact_posterior.py --test 2 --f_sky 0.1 --K 32 --test_sets $TS --outdir results_v5/exact
# standard and forward-modeled fits to the pseudo-spectra (CPU, needs NaMaster)
python scripts/calibrated_pseudo_cl.py --f_sky 0.1 --K 20 --coupled --test_sets $TS --outdir results_v5/nmt
# one network: resumes from its checkpoint, one JSON and one file of predictions per run
python scripts/train_controls.py --test 2 --arch spin2 --regime fresh --f_sky 0.1 --seed 42 --test_sets $TS --outdir runs
# the list of all the trainings of the paper
python scripts/config_list.py names
# collect everything in results_v5/summary.json, and check it
python scripts/summarize_v5.py results_v5
python scripts/validate_campaign.py --test_sets $TS --complete
```

The Slurm jobs that ran the campaign are `slurm/controls_*.slurm` and `slurm/exact_*.slurm`. The figures and
tables are made in the repository of the paper from `results_v5/`.

## Layout

```
src/torch_harmonics_healpix/
    harmonic_basis.py               harmonics on the HEALPix pixels, as dense matrices
    data_generation*.py             simulated maps of Tests 1, 2, 3
    models/harmonic_spectral_cnn.py SpectralCNN of the paper
    models/nnhealpix.py             NNhealpix
scripts/
    exact_posterior.py              exact pixel posterior
    calibrated_pseudo_cl.py         fits to the pseudo-spectra
    train_controls.py               training of all the networks, one protocol
    config_list.py                  list of the trainings
    error_origin.py                 what the networks miss, map by map
    input_information.py            what the input layer of each network keeps
    dynamic_range.py                role of the faint multipoles
    summarize_v5.py                 results_v5/summary.json
    validate_campaign.py            checks of the maps and of all the results
results_v5/                         results of the paper
tests/                              see below
```

The other training scripts and the directories `results_v4/` and `results_v4b/` belong to an earlier
version of this analysis. They are not used in the paper, and their conclusions are superseded
(see [BENCHMARKS.md](BENCHMARKS.md)).

## Tests

```bash
python -m mypy
python -m pytest tests/
```

- `test_revision_scripts.py` runs the scripts end to end on small synthetic test sets.
- `test_symmetries.py` tests relations that hold whatever the implementation, and facts quoted in the paper.
- `test_validate_campaign.py` plants mistakes in maps and results, and requires `validate_campaign.py` to find them.
- `test_pseudo_spectra.py` needs NaMaster and is skipped without it. CI runs it in a separate conda job.

## References

1. Krachmalnicoff & Tomasi (2019), *Convolutional neural networks on the HEALPix sphere*, A&A 628, A129, [arXiv:1902.04083](https://arxiv.org/abs/1902.04083)
2. Bonev et al. (2023), *Spherical Fourier Neural Operators*, ICML, [arXiv:2306.03838](https://arxiv.org/abs/2306.03838)
