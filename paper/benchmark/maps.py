"""Maps of the three tests of Krachmalnicoff & Tomasi (2019, KT19), drawn with healpy.

These functions made the archived test sets (``make_test_sets.py``). The order of the random
numbers matters: with the same seed they return the same maps. The training maps have the same
statistics but are drawn in bulk on the GPU, by ``train.Simulator``.

The tests are at N_side = 16. Test 2 can be repeated at another ``nside``, with all the scales of the spectra, and the
largest multipole, proportional to it.
"""

import healpy as hp
import numpy as np

NSIDE = 16
LMAX = 3 * NSIDE - 1
PEAK_RANGE = 5.0, 20.0  # uniform prior of the peak multipoles, Tests 1 and 2, at N_side = 16
TAU_RANGE = 0.03, 0.08  # uniform prior of the optical depth, Test 3


def peak_range(nside=NSIDE):
    """Limits of the uniform prior of the peak multipoles."""
    return PEAK_RANGE[0] * nside / NSIDE, PEAK_RANGE[1] * nside / NSIDE


def peak_spectrum(ell, peak, nside=NSIDE):
    """Spectrum of Tests 1 and 2: a Gaussian of width 5 (at N_side = 16) centered on ``peak``, over a floor of 1e-5."""
    return np.exp(-((ell - peak) ** 2) / (50 * (nside / NSIDE) ** 2)) + 1e-5


def test2_file(f_sky, nside=NSIDE):
    """Name of the archived test set of Test 2."""
    return f"test2_cnn_{'' if nside == NSIDE else f'nside{nside}_'}fsky{f_sky}.h5"


def _synfast(cl, rng, nside=NSIDE):
    """healpy.synfast, which uses the global numpy generator, seeded from ``rng``."""
    state = np.random.get_state()
    np.random.seed(int(rng.integers(0, 2**31)))
    maps = hp.synfast(cl, nside=nside, lmax=3 * nside - 1, new=True)
    np.random.set_state(state)
    return maps


def scalar_map(peak, noise, rng):
    """Map of Test 1, with white noise of rms ``noise`` per pixel."""
    m = _synfast(peak_spectrum(np.arange(LMAX + 1), peak), rng)
    if noise > 0:
        m = m + rng.normal(0, noise, size=m.shape)
    return m.astype(np.float32)


def polarization_map(cl_ee, cl_bb, rng, nside=NSIDE):
    """Noiseless Q and U, shape (2, npix), with the given spectra and no EB correlation."""
    zero = np.zeros(3 * nside)
    # with new=True the order of the spectra is TT, EE, BB, TE, EB, TB
    maps = _synfast(np.array([np.full(3 * nside, 1e-5), cl_ee, cl_bb, zero, zero, zero]), rng, nside)
    return maps[1:].astype(np.float32)


def sky_mask(f_sky, nside=NSIDE):
    """Observed pixels: a circular cap that covers ``f_sky`` of the sky, always around the same point."""
    if f_sky >= 1:
        return np.ones(hp.nside2npix(nside), dtype=bool)
    rng = np.random.default_rng(0)
    theta0, phi0 = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    cos_distance = np.sin(theta) * np.sin(theta0) * np.cos(phi - phi0) + np.cos(theta) * np.cos(theta0)
    return np.arccos(np.clip(cos_distance, -1, 1)) <= np.arccos(1 - 2 * f_sky)


def add_test_noise(maps, noise, seed=2026):
    """Add white noise of rms ``noise`` per pixel to the archived maps of Tests 2 and 3, which are noiseless.

    All the estimators must see the same noisy maps, so the realization is fixed by ``seed``.
    """
    if noise == 0:
        return maps
    return maps + noise * np.random.default_rng(seed).standard_normal(maps.shape).astype(np.float32)


def camb_spectra(tau):
    """C_l^EE and C_l^BB in muK^2 for l = 0 to 47; the other parameters are fixed near Planck 2018."""
    import camb

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.4, ombh2=0.0224, omch2=0.120, tau=tau)
    pars.InitPower.set_params(As=2.1e-9, ns=0.965)
    pars.WantTensors = True
    pars.set_for_lmax(LMAX)
    # raw_cl: C_l and not l (l + 1) C_l / 2 pi. The B modes come from lensing only.
    cl = camb.get_results(pars).get_total_cls(LMAX, CMB_unit="muK", raw_cl=True)
    return cl[:, 1], cl[:, 2]
