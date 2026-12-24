#!/usr/bin/env python3
"""Make the test sets of the paper, or check that this code reproduces the archived ones.

The files are archived at https://doi.org/10.5281/zenodo.25252749, 1000 maps per configuration:

  test1_cnn_noise{0,5,10,15}.h5             maps (n, npix) with noise, ell_p
  test2_cnn_fsky{1.0,0.5,0.2,0.1,0.05}.h5   maps (n, 2, npix), noiseless, ell_ep_bp, mask
  test2_cnn_nside32_fsky0.1.h5              the same at N_side = 32, with the multipoles of the spectra doubled
  test3_cnn.h5                              maps (n, 2, npix), noiseless, tau_spectrum_index, mask
  test3_tau_grid.fits                       5000 pairs of CAMB spectra and their values of tau

The maps of Tests 2 and 3 are stored without the mask. The second column of tau_spectrum_index is
the row of the grid. TEST_SETS.md describes the files for the users of the archive.

Usage:
  python paper/make_test_sets.py DIR           write the files that are missing, also the CAMB grid
  python paper/make_test_sets.py DIR --check   compare the first maps of every file, seconds
"""

import argparse
import os
from multiprocessing import Pool

import h5py
import numpy as np
from astropy.io import fits

from benchmark.maps import (NSIDE, PEAK_RANGE, TAU_RANGE, camb_spectra, peak_range, peak_spectrum, polarization_map, scalar_map,
                            sky_mask, test2_file)

N_MAPS, SEED = 1000, 9999
N_GRID, GRID_SEED = 5000, 142


def tau_grid(path):
    """tau and the EE and BB spectra of the grid, computed with CAMB if the file does not exist."""
    if not os.path.exists(path):
        tau = np.random.default_rng(GRID_SEED).uniform(*TAU_RANGE, N_GRID)
        with Pool() as pool:
            cl = np.array(pool.map(camb_spectra, tau, chunksize=16))
        columns = dict(TAU_VALUES=tau.astype(np.float32), CL_EE=cl[:, 0], CL_BB=cl[:, 1])
        fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(v, name=k) for k, v in columns.items()]).writeto(path)
    with fits.open(path) as h:
        return [h[k].data.astype(h[k].data.dtype.newbyteorder("=")) for k in ("TAU_VALUES", "CL_EE", "CL_BB")]


def make_sets(grid, n_maps):
    """Yield (file name, {dataset: array}) for every test set, with the first ``n_maps`` maps."""
    for noise in (0, 5, 10, 15):
        peak = np.random.default_rng(SEED).uniform(*PEAK_RANGE, N_MAPS).astype(np.float32)
        rng = np.random.default_rng(SEED + 1000)
        yield f"test1_cnn_noise{noise}.h5", dict(maps=np.array([scalar_map(p, noise, rng) for p in peak[:n_maps]]), ell_p=peak)
    # Test 2: the same skies for all the masks
    for nside, skies in ((NSIDE, (1.0, 0.5, 0.2, 0.1, 0.05)), (32, (0.1,))):
        rng, ell = np.random.default_rng(SEED), np.arange(3 * nside)
        peaks = np.array([rng.uniform(*peak_range(nside), N_MAPS) for _ in "EB"]).astype(np.float32).T
        maps = np.array([polarization_map(*(peak_spectrum(ell, p, nside) for p in eb), rng, nside) for eb in peaks[:n_maps]])
        for f_sky in skies:
            yield test2_file(f_sky, nside), dict(maps=maps, ell_ep_bp=peaks, mask=sky_mask(f_sky, nside).astype(np.float32))
    tau, ee, bb = grid
    rng = np.random.default_rng(SEED)
    row = rng.integers(0, len(tau), N_MAPS)
    maps = np.array([polarization_map(ee[i], bb[i], rng) for i in row[:n_maps]])
    yield "test3_cnn.h5", dict(maps=maps, tau_spectrum_index=np.stack([tau[row], row], 1), mask=sky_mask(1).astype(np.float32))


def attributes(name):
    """The HDF5 attributes of one of the files."""
    test = int(name[4])
    noise = float(name[:-3].split("noise")[1]) if test == 1 else 0.0
    f_sky = float(name[:-3].split("fsky")[1]) if test == 2 else 1.0
    nside = int(name.split("nside")[1].split("_")[0]) if "nside" in name else NSIDE
    out = dict(test=test, nside=nside, lmax=3 * nside - 1, ordering="RING", n_maps=N_MAPS, seed=SEED, noise_std=noise, f_sky=f_sky)
    if test < 3:
        out["sigma_p"] = 5.0 * nside / NSIDE  # width of the peak of the spectra
    out["description"] = {1: "scalar maps with noise; ell_p: peak of the spectrum",
                          2: "noiseless Q and U maps, not masked; ell_ep_bp: peaks of the EE and BB spectra",
                          3: "noiseless Q and U maps; tau_spectrum_index: tau, and row of test3_tau_grid.fits"}[test]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", help="directory of the test sets")
    p.add_argument("--check", action="store_true", help="compare with existing files instead of writing")
    p.add_argument("--n_check", type=int, default=20, help="maps to compare per file")
    a = p.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    grid = tau_grid(os.path.join(a.dir, "test3_tau_grid.fits"))
    for name, data in make_sets(grid, a.n_check if a.check else N_MAPS):
        if not a.check and os.path.exists(os.path.join(a.dir, name)):
            print(name, "exists", flush=True)
            continue
        with h5py.File(os.path.join(a.dir, name), "r" if a.check else "w") as h:
            if a.check:
                for k, v in data.items():
                    # the last bits of the harmonic transform depend on the healpy build
                    if not np.allclose(h[k][:len(v)], v, rtol=0, atol=1e-5):
                        raise SystemExit(f"{name}: {k} differs from the archive")
            else:
                h.attrs.update(attributes(name))
                for k, v in data.items():
                    h.create_dataset(k, data=np.asarray(v, float) if k == "maps" else v, compression="gzip")
        print(name, "reproduced" if a.check else "written", flush=True)


if __name__ == "__main__":
    main()
