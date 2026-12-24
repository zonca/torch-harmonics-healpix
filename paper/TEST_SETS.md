# Test maps for "Spectral and pixel-space convolutional networks for CMB parameter estimation on HEALPix maps"

The simulated maps on which all the methods of the paper are compared: the exact posterior, the fits to the pseudo-spectra,
and the neural networks. There are 1000 Gaussian maps for each configuration, at N_side = 16 (3072 pixels, RING ordering),
with multipoles up to 47 and without a pixel window. One file repeats a configuration at N_side = 32 (12,288 pixels), with multipoles up to 95.

| File | Maps | Parameters |
|---|---|---|
| `test1_cnn_noise{0,5,10,15}.h5` | scalar, full sky, with white noise of this rms per pixel | `ell_p`, peak of the spectrum |
| `test2_cnn_fsky{1.0,0.5,0.2,0.1,0.05}.h5` | Q and U, noiseless | `ell_ep_bp`, peaks of the EE and BB spectra |
| `test2_cnn_nside32_fsky0.1.h5` | Q and U, noiseless, at N_side = 32 | `ell_ep_bp`, between 10 and 40 |
| `test3_cnn.h5` | Q and U, full sky, noiseless | `tau_spectrum_index`, the optical depth and the row of its spectra in the grid |
| `test3_tau_grid.fits` | | the 5000 pairs of spectra of Test 3: `TAU_VALUES`, `CL_EE`, `CL_BB` |

`network_predictions.zip` contains the results of the 240 trained networks of the paper, two files for each: `*_pred.npz` with its
estimates for the test maps (`test_pred`) and for the 10,000 validation maps (`val_pred`) and the true values (`test_true`,
`val_true`), and `*.json` with its settings and the history of its training. The names are explained in `paper/results/README.md`
of the code, and the networks are at <https://huggingface.co/zonca/torch-harmonics-healpix>.

## Layout of the HDF5 files

- `maps`: `(1000, npix)` for Test 1 and `(1000, 2, npix)`, Q and then U, for Tests 2 and 3, in double precision.
  Q and U follow the polarization convention of HEALPix (COSMO). The maps of Test 3 are in µK; the units of Tests 1 and 2 are arbitrary.
- `mask`: `(npix,)`, 1 in the observed pixels and 0 elsewhere, in the files of Tests 2 and 3. **The maps are not masked:**
  multiply them by the mask before using them.
- the parameters of each map, in the dataset named in the table.
- the attributes of the file record N_side, the largest multipole, the noise, the sky fraction, and the seed.

The five files of Test 2 at N_side = 16 contain the same skies with different masks.

```python
import h5py

with h5py.File("test2_cnn_fsky0.1.h5") as f:
    maps = f["maps"][:] * f["mask"][:]     # Q and U, (1000, 2, 3072)
    peaks = f["ell_ep_bp"][:]              # (1000, 2)
```

## How the maps were made

The spectra of Tests 1 and 2 are exp(-(l - l_p)^2 / 50) + 1e-5, with the peaks uniform between 5 and 20. At N_side = 32 all
the multipoles are twice as large: exp(-(l - l_p)^2 / 200) + 1e-5, with the peaks between 10 and 40. Those of Test 3 were
computed with CAMB for 5000 values of the optical depth, uniform between 0.03 and 0.08, with the other parameters of the
*Planck* 2018 best fit. The maps are made with `healpy.synfast`.

The code is at <https://github.com/zonca/torch-harmonics-healpix>. There `paper/make_test_sets.py` makes these files, or
checks that they are reproduced, and `add_test_noise` in `paper/benchmark/maps.py` adds the noise of the noisy cases of
Test 2, always with the same seed.
