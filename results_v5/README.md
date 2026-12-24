# results_v5: results of the paper

Per-map estimates of every method on the same archived test maps
([Zenodo 25252749](https://doi.org/10.5281/zenodo.25252749), 1000 maps per
configuration), so that all comparisons are paired. The paper reads
`summary.json`, `dynamic_range.json`, `error_origin.json`, `input_information.json`, and, for two figures, the run
histories and the bandpower ratios.

| Path | Content | Written by |
|------|---------|------------|
| `pred/*_pred.npz` | network estimates on the test maps (`test_pred`, `test_true`) and on the validation maps | `scripts/train_controls.py` |
| `runs/*.json` | settings, training history `[epoch, train loss, validation error %]`, test errors | `scripts/train_controls.py` |
| `exact/exact_*.npz`, `.json` | exact posterior: `truth`, `mean`, `sd`, `med` (minimizes the fractional error), `mode` | `scripts/exact_posterior.py` |
| `nmt/nmt_*.npz`, `.json` | pseudo-spectrum fits: `v4b` (standard), `lnVar`, `calibrated` | `scripts/calibrated_pseudo_cl.py` |
| `nmt/ratios_*.json` | exact over assumed bandpower rms and mean, three peak positions | the same with `--ratios_only` |
| `dynamic_range.json` | exact error against noise, and Fisher information by spectrum level | `scripts/dynamic_range.py` |
| `error_origin.json` | correlation of the network errors with those of the optimal estimator on noisy maps | `scripts/error_origin.py` |
| `input_information.json` | error of the best estimator given only the input of each network | `scripts/input_information.py` |
| `summary.json` | every statistic quoted in the paper | `scripts/summarize_v5.py` |

## Names

`t{test}_{method}_{regime}_fsky{f}_noise{sigma}_seed{s}`

- **method:** the SpectralCNN is `spin2` in Tests 2 and 3 and `spectral` in Test 1, after the
  spin of its input maps; the network is the same. `nnhealpix` is the re-implementation of
  the KT19 network, `mlpcl` the regression on the pseudo-spectra.
- **regime:** `fixed`, 10^5 maps generated once, as in KT19 ("stored" in the paper); `fresh`,
  the same 10^5 labels with a new sky realization every epoch.
- **noise:** white noise rms per pixel. For Test 2 it is added to the archived
  noiseless maps by `data_generation_test2.add_test_noise`, with a fixed seed.
- `K{n}` is the number of Chebyshev nodes per parameter and `reg{x}` the
  regularizing noise. The summary uses the largest K; smaller ones document convergence.

## Checks

- `scripts/validate_campaign.py --test_sets $TS` checks every file here and the archived
  maps: whitened harmonic coefficients, calibration of the exact posteriors, settings and
  stopping epoch of every training, and that no estimator beats the exact posterior.
  `--skip_maps` leaves out the maps and takes seconds; `--complete` also requires all runs.
- `train_controls.py` compares its simulated maps with the archived ones before each
  training and refuses to start if they differ. Runs since 23 December 2026 store the
  result (`archive_deviation`), the commit (`code_version`), and the learning rate of
  each epoch (fourth column of `history`).
- `summary.json` stores, for every run, the difference between test and validation
  errors in standard errors (`val_test_pull`), and `summarize_v5.py` warns above 4. The
  validation maps are simulated during training and the test maps are archived, so a
  larger value means that the two do not follow the same distribution.

## Reproducing

```bash
export PYTHONPATH=src TS=/path/to/test_sets
# reference estimators (CPU; the pseudo-spectrum fits need NaMaster, e.g. from conda-forge)
python scripts/exact_posterior.py --test 2 --f_sky 0.1 --K 32 --test_sets $TS --outdir results_v5/exact
python scripts/calibrated_pseudo_cl.py --f_sky 0.1 --K 20 --coupled --test_sets $TS --outdir results_v5/nmt
python scripts/calibrated_pseudo_cl.py --f_sky 0.1 --ratios_only --test_sets $TS --outdir results_v5/nmt
python scripts/dynamic_range.py --out results_v5/dynamic_range.json
python scripts/error_origin.py --test_sets $TS --results results_v5  # after the networks
# one network; scripts/config_list.py {gpu,cpu,mlp} prints the arguments of the whole campaign
python scripts/train_controls.py --test 2 --arch nnhealpix --regime fixed --f_sky 0.1 --seed 42 \
    --test_sets $TS --outdir out
# summary, then tables and figures in the paper repository
python scripts/summarize_v5.py results_v5
```

On Popeye the campaign runs from `slurm/controls_{gpu,cpu}_popeye.slurm` and
`slurm/exact_*_popeye.slurm`. The array tasks share one list: finished and running
configurations are skipped through lock files, and an interrupted run resumes from
its last epoch, so a preempted job only needs to be requeued.
