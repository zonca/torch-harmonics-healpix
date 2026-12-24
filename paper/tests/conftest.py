"""Shared by the tests of the paper: small test sets with the layout of the archive.

Their maps come from healpy, not from the simulator of train.py or from benchmark.basis, so the
estimators are tested on data made independently.
"""

import h5py
import healpy as hp
import numpy as np
import pytest

from benchmark.maps import peak_spectrum, polarization_map, scalar_map, sky_mask

ELL = np.arange(48)


@pytest.fixture(scope="session")
def polarization():
    """250 noiseless full-sky Q, U maps of Test 2, and their two peaks."""
    rng = np.random.default_rng(1)
    par = rng.uniform(5, 20, (250, 2))
    return np.array([polarization_map(peak_spectrum(ELL, e), peak_spectrum(ELL, b), rng) for e, b in par], float), par


@pytest.fixture(scope="session")
def scalar():
    """250 maps of Test 1 with noise of rms 5, and their peaks."""
    rng = np.random.default_rng(2)
    par = rng.uniform(5, 20, (250, 1))
    return np.array([scalar_map(p, 5.0, rng) for p in par[:, 0]], float), par


@pytest.fixture(scope="session")
def test_sets(tmp_path_factory, polarization, scalar):
    """Directory with a few maps of each test, with the names of the archive."""
    root, rng = tmp_path_factory.mktemp("test_sets"), np.random.default_rng(5)
    with h5py.File(root / "test1_cnn_noise5.h5", "w") as h:
        h["maps"], h["ell_p"] = scalar[0][:24], scalar[1][:24, 0]
    for f in (0.05, 1.0):
        with h5py.File(root / f"test2_cnn_fsky{f}.h5", "w") as h:
            h["maps"], h["ell_ep_bp"] = polarization[0][:80], polarization[1][:80]
            h["mask"] = sky_mask(f).astype(np.float32)
    # another resolution, small to be fast: half the N_side, and multipoles half as large
    par, ell = rng.uniform(2.5, 10, (100, 2)), np.arange(24)
    cl = np.exp(-((ell - par[..., None]) ** 2) / 12.5) + 1e-5
    np.random.seed(6)
    with h5py.File(root / "test2_cnn_nside8_fsky0.5.h5", "w") as h:
        h["maps"] = np.array([hp.synfast([0 * ell, e, b, 0 * ell], 8, lmax=23, new=True)[1:] for e, b in cl])
        h["ell_ep_bp"], h["mask"] = par, sky_mask(0.5, 8).astype(np.float32)
    # toy spectra of Test 3: an amplitude tau^2 at low l on top of a fixed spectrum, and faint B modes
    from astropy.io import fits
    tau = rng.uniform(0.03, 0.08, 300)
    cl = np.where(ELL > 1, 1e-3 / np.maximum(ELL, 1.0) ** 2 + (tau[:, None] / 0.05) ** 2 * np.exp(-ELL / 4), 0)
    bb = np.where(ELL > 1, 1e-4 / np.maximum(ELL, 1.0), 0) * (tau[:, None] / 0.05) ** 2
    row = rng.integers(0, len(tau), 60)
    zero = np.zeros(48)
    np.random.seed(5)
    with h5py.File(root / "test3_cnn.h5", "w") as h:
        h["maps"] = np.array([hp.synfast([zero, cl[i], bb[i], zero], 16, lmax=47, new=True)[1:] for i in row])
        h["tau_spectrum_index"] = np.stack([tau[row], row], 1)
        h["mask"] = np.ones(3072, np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(tau, name="TAU_VALUES"), fits.ImageHDU(cl, name="CL_EE"),
                  fits.ImageHDU(bb, name="CL_BB")]).writeto(root / "test3_tau_grid.fits")
    return root
