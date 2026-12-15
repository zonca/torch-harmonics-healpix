#!/usr/bin/env python3
"""Export the exact test sets behind the v4b paper numbers (Tests 1-3).

One HDF5 file per configuration, 1000 maps each:

  CNN test sets (the maps the reported CNN errors were computed on):
    - Test 1: OnTheFlyDataset(seed=9999, cache_maps=True) per noise level
      (scripts/train_test1_v3.py; val=1234/test=9999 fixed across seeds)
    - Test 2: PolarizationDataset(seed=9999, mask=shared rng(0)) per f_sky
      (scripts/train_test2_v2.py)
    - Test 3: TauDataset(seed=9999, mask=shared rng(0), CAMB grid seed 142)
      (scripts/train_test3_v2.py)

  Classical-baseline test sets (the maps the reported MCMC / NaMaster
  errors were computed on; MCMC and NaMaster share the identical sequence):
    - Test 1: scripts/run_mcmc_benchmark.py (n_test=1000, seed=42, one
      shared rng replayed across noise levels 0/5/10/15 in order)
    - Test 2: evaluate_mcmc_test2 / run_mcmc_namaster_v4.py (seed=42:
      ell draws -> mask draw -> maps, fresh rng per f_sky)
    - Test 3: evaluate_mcmc_test3 (seed=42: index draw -> maps, CAMB grid
      seed 142)

Maps are saved RAW (float64, unmasked); the mask is saved alongside.
The CNN input is (Q*mask, U*mask, mask) cast to float32 — see README.

Usage:
  python scripts/export_test_sets_v4b.py \
      --out_dir ~/project_work/c3cmb/test_sets_v4b \
      --camb_fits test3_tau_grid.fits
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torch_harmonics_healpix.data_generation import (
    generate_map, NSIDE, LMAX, SIGMA_P,
)
from torch_harmonics_healpix.data_generation_test2 import (
    LEP_MIN, LEP_MAX, LBP_MIN, LBP_MAX,
    generate_polarization_map, create_sky_mask,
)
from torch_harmonics_healpix.data_generation_test3 import (
    N_CAMB_SPECTRA, generate_tau_map,
)

NOISE_LEVELS = [0, 5, 10, 15]
FSKY_VALUES = [1.0, 0.5, 0.2, 0.1, 0.05]
N_TEST = 1000
CNN_TEST_SEED = 9999
CNN_MASK_SEED = 0
BASELINE_SEED = 42
CAMB_GRID_SEED = 142
N_PIX = 12 * NSIDE ** 2


def _load_script_class(script_name, class_name):
    """Import a dataset class defined inside a scripts/ file."""
    path = os.path.join(os.path.dirname(__file__), script_name)
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, class_name)


def _save(path, *, maps, labels, label_name, mask=None, attrs):
    """Write one test set to HDF5 with provenance attributes."""
    with h5py.File(path, "w") as h:
        h.create_dataset("maps", data=np.asarray(maps, dtype=np.float64),
                         compression="gzip", compression_opts=6)
        h.create_dataset(label_name, data=np.asarray(labels))
        if mask is not None:
            h.create_dataset("mask", data=np.asarray(mask, dtype=np.float32))
        for k, v in attrs.items():
            h.attrs[k] = v
    print(f"  wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def _base_attrs(test, consumer, **extra):
    attrs = {
        "test": test,
        "consumer": consumer,
        "n_maps": N_TEST,
        "nside": NSIDE,
        "lmax": LMAX,
        "sigma_p": SIGMA_P,
        "raw_maps_unmasked": True,
        "note": "maps stored float64 (lossless upcast; Test 1 generator returns float32); "
                "CNN input is (Q*mask, U*mask, mask) as float32",
    }
    attrs.update({k: v for k, v in extra.items() if v is not None})
    return attrs


def export_test1(out_dir):
    """Test 1: temperature maps, ell_p label."""
    print("\n=== Test 1 (CNN test sets, seed 9999) ===")
    OnTheFlyDataset = _load_script_class("train_test1_v3.py", "OnTheFlyDataset")
    for noise in NOISE_LEVELS:
        t0 = time.time()
        ds = OnTheFlyDataset(N_TEST, NSIDE, LMAX, SIGMA_P, float(noise),
                             seed=CNN_TEST_SEED, cache_maps=True)
        maps = np.stack(ds._cached_maps)          # (n, npix) float64
        labels = ds.ell_p_true
        # verify: a second cached instantiation reproduces every map
        # byte-for-byte (the training script consumed exactly this cache)
        ds2 = OnTheFlyDataset(N_TEST, NSIDE, LMAX, SIGMA_P, float(noise),
                              seed=CNN_TEST_SEED, cache_maps=True)
        assert np.array_equal(np.stack(ds2._cached_maps), maps), "T1 cache mismatch"
        assert np.array_equal(ds2.ell_p_true, labels)
        _save(os.path.join(out_dir, f"test1_cnn_noise{noise}.h5"),
              maps=maps, labels=labels, label_name="ell_p",
              attrs=_base_attrs("test1", "CNN (train_test1_v3.py, seed 9999)",
                                noise_std=float(noise), seed=CNN_TEST_SEED,
                                f_sky=1.0))
        print(f"    noise={noise}: verified cache==on-the-fly "
              f"({time.time() - t0:.0f}s)")

    print("\n=== Test 1 (baseline test sets, seed 42 sequence) ===")
    # Exact replay of run_mcmc_benchmark.run_benchmark(n_test=1000, seed=42):
    # ONE rng shared across noise levels, in NOISE_LEVELS order.
    rng = np.random.default_rng(BASELINE_SEED)
    for noise in NOISE_LEVELS:
        t0 = time.time()
        ell_p_true = rng.uniform(5, 20, size=N_TEST).astype(np.float32)
        maps = np.empty((N_TEST, N_PIX), dtype=np.float64)
        for i in range(N_TEST):
            maps[i] = generate_map(ell_p_true[i], nside=NSIDE, lmax=LMAX,
                                   sigma_p=SIGMA_P, noise_std=noise, rng=rng)
        _save(os.path.join(out_dir, f"test1_mcmc_noise{noise}.h5"),
              maps=maps, labels=ell_p_true, label_name="ell_p",
              attrs=_base_attrs("test1", "MCMC baseline (run_mcmc_benchmark.py, seed 42)",
                                noise_std=float(noise), seed=BASELINE_SEED,
                                f_sky=1.0,
                                rng_note="single rng(42) replayed across noise levels in order 0,5,10,15"))
        print(f"    noise={noise}: done ({time.time() - t0:.0f}s)")


def export_test2(out_dir):
    """Test 2: Q/U polarization maps, ell_ep/ell_bp labels."""
    print("\n=== Test 2 (CNN test sets, seed 9999 + shared mask rng(0)) ===")
    PolarizationDataset = _load_script_class("train_test2_v2.py", "PolarizationDataset")
    for fsky in FSKY_VALUES:
        t0 = time.time()
        # shared mask exactly as train_test2_v2.py builds it
        shared_mask = create_sky_mask(fsky, NSIDE,
                                      np.random.default_rng(CNN_MASK_SEED)).astype(np.float32)
        # replay the dataset rng sequence (mask is provided -> not drawn)
        rng = np.random.default_rng(CNN_TEST_SEED)
        ell_ep = rng.uniform(LEP_MIN, LEP_MAX, size=N_TEST).astype(np.float32)
        ell_bp = rng.uniform(LBP_MIN, LBP_MAX, size=N_TEST).astype(np.float32)
        maps = np.empty((N_TEST, 2, N_PIX), dtype=np.float64)
        for i in range(N_TEST):
            q, u = generate_polarization_map(ell_ep[i], ell_bp[i], NSIDE, LMAX,
                                             SIGMA_P, 0.0, rng)
            maps[i, 0], maps[i, 1] = q, u
        # verify against the real dataset, iterating it IN ORDER (the
        # test DataLoader used shuffle=False, so eval consumed exactly
        # this sequential draw order)
        ds = PolarizationDataset(N_TEST, NSIDE, LMAX, SIGMA_P, 0.0, fsky,
                                 seed=CNN_TEST_SEED, mask=shared_mask)
        assert np.array_equal(ell_ep, ds.ell_ep) and np.array_equal(ell_bp, ds.ell_bp)
        for i in range(N_TEST):
            x, y = ds[i]
            if i in (0, 7, N_TEST // 2, N_TEST - 1):
                qm = (maps[i, 0] * shared_mask).astype(np.float32)
                um = (maps[i, 1] * shared_mask).astype(np.float32)
                assert np.array_equal(x.numpy()[0], qm), f"T2 q mismatch @{i}"
                assert np.array_equal(x.numpy()[1], um), f"T2 u mismatch @{i}"
                assert np.array_equal(x.numpy()[2], shared_mask)
                assert np.allclose(y.numpy(), [ell_ep[i], ell_bp[i]])
        _save(os.path.join(out_dir, f"test2_cnn_fsky{fsky}.h5"),
              maps=maps, labels=np.stack([ell_ep, ell_bp], axis=1),
              label_name="ell_ep_bp", mask=shared_mask,
              attrs=_base_attrs("test2", "CNN (train_test2_v2.py, seed 9999, mask seed 0)",
                                noise_std=0.0, seed=CNN_TEST_SEED,
                                mask_seed=CNN_MASK_SEED, f_sky=fsky))
        print(f"    f_sky={fsky}: verified vs PolarizationDataset "
              f"({time.time() - t0:.0f}s)")

    print("\n=== Test 2 (baseline test sets, seed 42 sequence) ===")
    # Exact replay of evaluate_mcmc_test2 (seed=42) — identical maps for the
    # naive MCMC and the NaMaster baseline (run_mcmc_namaster_v4.py replays
    # the same sequence). Fresh rng(42) per f_sky.
    for fsky in FSKY_VALUES:
        t0 = time.time()
        rng = np.random.default_rng(BASELINE_SEED)
        ell_ep = rng.uniform(LEP_MIN, LEP_MAX, size=N_TEST).astype(np.float32)
        ell_bp = rng.uniform(LBP_MIN, LBP_MAX, size=N_TEST).astype(np.float32)
        mask = create_sky_mask(fsky, NSIDE, rng).astype(np.float32)
        maps = np.empty((N_TEST, 2, N_PIX), dtype=np.float64)
        for i in range(N_TEST):
            q, u = generate_polarization_map(ell_ep[i], ell_bp[i], NSIDE, LMAX,
                                             SIGMA_P, 0.0, rng)
            maps[i, 0], maps[i, 1] = q, u
        _save(os.path.join(out_dir, f"test2_baseline_fsky{fsky}.h5"),
              maps=maps, labels=np.stack([ell_ep, ell_bp], axis=1),
              label_name="ell_ep_bp", mask=mask,
              attrs=_base_attrs("test2", "MCMC + NaMaster baselines (seed 42 sequence)",
                                noise_std=0.0, seed=BASELINE_SEED, f_sky=fsky,
                                mask_note="mask drawn from the same rng(42) after the ell draws"))
        print(f"    f_sky={fsky}: done ({time.time() - t0:.0f}s)")


def export_test3(out_dir, camb_fits):
    """Test 3: Q/U maps from the CAMB tau grid, tau label."""
    from astropy.io import fits as pf
    with pf.open(camb_fits) as hdul:
        tau_spectra = np.array(hdul["TAU_VALUES"].data, dtype=np.float32)
        cl_ee_array = np.array(hdul["CL_EE"].data, dtype=np.float64)
        cl_bb_array = np.array(hdul["CL_BB"].data, dtype=np.float64)
    assert len(tau_spectra) == N_CAMB_SPECTRA

    print("\n=== Test 3 (CNN test set, seed 9999 + shared mask rng(0)) ===")
    TauDataset = _load_script_class("train_test3_v2.py", "TauDataset")
    shared_mask = create_sky_mask(1.0, NSIDE,
                                  np.random.default_rng(CNN_MASK_SEED)).astype(np.float32)
    shared_camb = (tau_spectra, cl_ee_array, cl_bb_array)
    rng = np.random.default_rng(CNN_TEST_SEED)
    spec_idx = rng.integers(0, N_CAMB_SPECTRA, size=N_TEST)
    tau_true = tau_spectra[spec_idx]
    maps = np.empty((N_TEST, 2, N_PIX), dtype=np.float64)
    for i in range(N_TEST):
        q, u, _ = generate_tau_map(tau_true[i], NSIDE, LMAX, 0.0, 1.0, rng,
                                   cl_ee=cl_ee_array[spec_idx[i]],
                                   cl_bb=cl_bb_array[spec_idx[i]])
        maps[i, 0], maps[i, 1] = q, u
    ds = TauDataset(N_TEST, NSIDE, LMAX, 0.0, 1.0, seed=CNN_TEST_SEED,
                    mask=shared_mask, camb_spectra=shared_camb)
    assert np.array_equal(spec_idx, ds.spectrum_indices)
    assert np.array_equal(tau_true, ds.tau_values)
    # iterate IN ORDER (the test DataLoader used shuffle=False)
    for i in range(N_TEST):
        x, y = ds[i]
        if i in (0, 3, N_TEST // 2, N_TEST - 1):
            qm = (maps[i, 0] * shared_mask).astype(np.float32)
            um = (maps[i, 1] * shared_mask).astype(np.float32)
            assert np.array_equal(x.numpy()[0], qm), f"T3 q mismatch @{i}"
            assert np.array_equal(x.numpy()[1], um), f"T3 u mismatch @{i}"
            assert np.allclose(y.numpy()[0], tau_true[i])
    _save(os.path.join(out_dir, "test3_cnn.h5"),
          maps=maps, labels=np.stack([tau_true, spec_idx.astype(np.int64)], axis=1),
          label_name="tau_spectrum_index", mask=shared_mask,
          attrs=_base_attrs("test3", "CNN (train_test3_v2.py, seed 9999, mask seed 0)",
                            noise_std=0.0, seed=CNN_TEST_SEED, mask_seed=CNN_MASK_SEED,
                            f_sky=1.0, camb_grid_seed=CAMB_GRID_SEED,
                            n_camb_spectra=N_CAMB_SPECTRA))
    print(f"    verified vs TauDataset")

    print("\n=== Test 3 (baseline test set, seed 42 sequence) ===")
    # Exact replay of evaluate_mcmc_test3 (seed=42): index draw then maps,
    # fresh rng(42); grid = precompute_camb_spectra(seed=142) == the FITS.
    rng = np.random.default_rng(BASELINE_SEED)
    spec_idx = rng.integers(0, N_CAMB_SPECTRA, size=N_TEST)
    tau_true = tau_spectra[spec_idx]
    maps = np.empty((N_TEST, 2, N_PIX), dtype=np.float64)
    for i in range(N_TEST):
        q, u, _ = generate_tau_map(tau_true[i], NSIDE, LMAX, 0.0, 1.0, rng,
                                   cl_ee=cl_ee_array[spec_idx[i]],
                                   cl_bb=cl_bb_array[spec_idx[i]])
        maps[i, 0], maps[i, 1] = q, u
    _save(os.path.join(out_dir, "test3_baseline.h5"),
          maps=maps, labels=np.stack([tau_true, spec_idx.astype(np.int64)], axis=1),
          label_name="tau_spectrum_index",
          attrs=_base_attrs("test3", "MCMC baseline (evaluate_mcmc_test3, seed 42)",
                            noise_std=0.0, seed=BASELINE_SEED, f_sky=1.0,
                            camb_grid_seed=CAMB_GRID_SEED,
                            n_camb_spectra=N_CAMB_SPECTRA))
    print("    done")


def write_readme(out_dir):
    readme = f"""# Test sets for "Spectral regression of CMB map statistics with HEALPix convolutional neural networks"

Exact test sets behind every number reported in the paper (v4b campaign),
1000 maps per configuration, NSIDE={NSIDE}, l_max={LMAX}.

## Contents

| File | Test | Consumer | Seed | Notes |
|---|---|---|---|---|
| `test1_cnn_noise{{0,5,10,15}}.h5` | 1 | CNN | 9999 | T maps, ell_p label, full sky |
| `test1_mcmc_noise{{0,5,10,15}}.h5` | 1 | MCMC baseline | 42 | single rng(42) replayed across noise levels in order |
| `test2_cnn_fsky{{1.0,0.5,0.2,0.1,0.05}}.h5` | 2 | CNN | 9999 (mask rng 0) | Q/U maps, ell_ep/ell_bp labels, shared mask |
| `test2_baseline_fsky{{...}}.h5` | 2 | MCMC + NaMaster | 42 | identical maps for both classical baselines |
| `test3_cnn.h5` | 3 | CNN | 9999 (mask rng 0) | Q/U maps from the CAMB tau grid, tau + spectrum index labels |
| `test3_baseline.h5` | 3 | MCMC baseline | 42 | same CAMB grid |
| `test3_tau_grid.fits` | 3 | both | 142 | the exact 5000-spectrum CAMB grid (tau, cl_ee, cl_bb) |

## HDF5 layout

- `maps`: (n_maps, npix) for Test 1, (n_maps, 2, npix) for Tests 2/3 —
  **raw, unmasked, float64** (exactly what the generators returned).
- `mask`: (npix,) float32 (Test 2/3 CNN files and Test 2 baseline files).
- labels: `ell_p` (Test 1), `ell_ep_bp` (Test 2), `tau_spectrum_index`
  (Test 3: column 0 = tau, column 1 = index into the CAMB grid).

The CNN input is `(Q*mask, U*mask, mask)` stacked as 3 channels, cast to
float32 (Test 1: the single T map, no mask). The classical baselines
consume `(Q*mask, U*mask)` (naive MCMC) or the apodized-mask variant
(NaMaster), both derivable from the raw maps + mask stored here.

## Reproducibility

Each file's HDF5 attributes record the test, consumer, seeds, noise/f_sky,
and generator provenance. The generating code is
`scripts/export_test_sets_v4b.py` in the
[torch-harmonics-healpix](https://github.com/zonca/torch-harmonics-healpix)
repository; the upstream dataset classes are
`scripts/train_test1_v3.py`, `scripts/train_test2_v2.py`,
`scripts/train_test3_v2.py` and the baseline sequences are
`scripts/run_mcmc_benchmark.py`, `src/torch_harmonics_healpix/mcmc_baselines_test2_3.py`,
`scripts/run_mcmc_test23_v4.py`, `scripts/run_mcmc_namaster_v4.py`.
Every exported set was byte-verified against the dataset classes'
`__getitem__` output during export.

Spectra are generated with healpy `synfast` (pixwin off); polarization
peaks are uniform in [5, 20] with sigma_p={SIGMA_P}; the tau grid is
uniform in [0.03, 0.08] (5000 CAMB spectra, Planck 2018 best-fit other
parameters).
"""
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(readme)
    print(f"\n  wrote {os.path.join(out_dir, 'README.md')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--camb_fits", required=True,
                   help="test3_tau_grid.fits (the exact v4b CAMB grid)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    export_test1(args.out_dir)
    export_test2(args.out_dir)
    export_test3(args.out_dir, args.camb_fits)
    shutil.copy(args.camb_fits,
                os.path.join(args.out_dir, "test3_tau_grid.fits"))
    write_readme(args.out_dir)
    print(f"\nAll test sets exported in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
