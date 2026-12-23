"""Tests of scripts/calibrated_pseudo_cl.py; they need NaMaster (conda install -c conda-forge namaster)."""

import json

import h5py
import healpy as hp
import numpy as np
import pytest

from torch_harmonics_healpix.data_generation_test2 import create_sky_mask, generate_polarization_map
from torch_harmonics_healpix.harmonic_basis import spin2_basis

from .script_loader import load_script, run_main

nmt = pytest.importorskip("pymaster", exc_type=ImportError)  # also skips a broken install
FSKY = 0.05


@pytest.fixture(scope="module")
def mod():
    return load_script("calibrated_pseudo_cl")


@pytest.fixture(scope="module")
def cap(mod):
    """Apodized cap, observed pixels, and the purified map -> alm operator."""
    mask = create_sky_mask(FSKY, 16, np.random.default_rng(0)).astype(float)
    apo = nmt.mask_apodization(mask, aposize=5.0, apotype="C1")
    obs = np.where(np.r_[apo, apo] > 0)[0]
    return mask, apo, obs, *mod.alm_operator(apo, obs, True)


@pytest.fixture(scope="module")
def workspace(cap):
    bins = nmt.NmtBin.from_nside_linear(16, 2)
    f0 = nmt.NmtField(cap[1], np.zeros((2, 3072)), purify_b=True)
    w = nmt.NmtWorkspace()
    w.compute_coupling_matrix(f0, f0, bins)
    return w, bins


def test_operator_and_deconvolution_reproduce_namaster(mod, cap, workspace):
    mask, apo, obs, A, _ = cap
    w, bins = workspace
    d = np.array(generate_polarization_map(9, 14, 16, 47, 5, 0.0, np.random.default_rng(3)), float)
    f = nmt.NmtField(apo, d * mask, purify_b=True)
    pcl = nmt.compute_coupled_cell(f, f)
    mine = mod.pseudo_spectra(A @ d.reshape(-1, 1)[obs], 48)[:, 0]
    assert np.allclose(mine, np.concatenate([pcl[0], pcl[1], pcl[3]]), atol=1e-10 * pcl[0].max())
    dec = w.decouple_cell(pcl)
    assert np.allclose(mod.deconvolution(w, bins) @ mine, np.r_[dec[0], dec[3]], rtol=1e-6)


def test_exact_moments_match_monte_carlo(mod, cap):
    """Mean and covariance of the coupled bandpowers against 4000 Gaussian skies with noise."""
    *_, obs, A, lrow = cap
    rows, noise, n = lrow < mod.LCUT, 0.5, 4000
    A, D = A[rows], mod.coupled_binning(mod.LCUT)
    ell, YE, YB = spin2_basis(16, 47)
    KE, KB = A @ YE[obs] * mod.peak(ell, 8) ** 0.5, A @ YB[obs] * mod.peak(ell, 15) ** 0.5
    mu, C = mod.moments(KE @ KE.T + KB @ KB.T + noise**2 * A @ A.T, D, mod.LCUT)
    rng = np.random.default_rng(1)
    alm = (KE @ rng.standard_normal((ell.size, n)) + KB @ rng.standard_normal((ell.size, n))
           + noise * A @ rng.standard_normal((len(obs), n)))
    x = D @ mod.pseudo_spectra(alm, mod.LCUT)
    s = np.sqrt(np.diag(C))
    assert np.all(np.abs(x.mean(1) - mu) < 5 * s / n**0.5)
    assert np.allclose(x.std(1) / s, 1, atol=0.12)
    assert np.allclose(np.corrcoef(x), C / np.outer(s, s), atol=0.12)


def test_full_sky_moments_are_the_textbook_ones(mod):
    """Without a mask <C_l> = C_l and Var = 2 C_l^2 / (2l+1), with no correlations."""
    ell = np.repeat(np.arange(8), 2 * np.arange(8) + 1)
    c = 1.0 / (1 + ell)
    mu, C = mod.moments(np.diag(np.r_[c, 2 * c]), np.eye(24), 8)
    q = np.arange(8)
    assert np.allclose(mu, np.r_[1 / (1 + q), 0 * q, 2 / (1 + q)])
    ee = 2 / (1 + q) ** 2 / (2 * q + 1)
    assert np.allclose(C, np.diag(np.r_[ee, ee, 4 * ee]))  # Var(EB) = C^EE C^BB / (2l+1)


def test_posterior_mean_of_a_gaussian(mod):
    x = np.cos(np.pi * (np.arange(20) + 0.5) / 20)
    n = 12.5 + 7.5 * x
    lnl = -0.5 * ((n[:, None] - 11) ** 2 + (n[None] - 14) ** 2 / 0.25)
    est, sd = mod.posterior_mean(lnl[:, :, None], x)
    assert np.allclose(est, [[11, 14]], atol=1e-3) and np.allclose(sd, [[1, 0.5]], atol=1e-3)


def test_standard_fit_recovers_noiseless_bandpowers(mod):
    be = mod.band_ell()
    d = np.r_[mod.peak(be, 7.3).mean(1), mod.peak(be, 16.1).mean(1)] + 0.02
    est = mod.standard_fit(d[:, None], np.full(len(be), 50.0), np.full(2 * len(be), 0.02), 0.0)
    assert np.allclose(est, [[7.3, 16.1]], atol=1e-3)


@pytest.mark.parametrize("noise", [0, 5])
def test_fits_end_to_end(mod, tmp_path, noise):
    """The calibrated fit is close to calibrated and more accurate than the standard one."""
    rng = np.random.default_rng(8)
    lab = rng.uniform(5, 20, (60, 2))
    with h5py.File(tmp_path / f"test2_cnn_fsky{FSKY}.h5", "w") as h:
        h["maps"] = np.array([generate_polarization_map(e, b, 16, 47, 5, 0.0, rng) for e, b in lab], float)
        h["ell_ep_bp"] = lab
        h["mask"] = create_sky_mask(FSKY, 16, np.random.default_rng(0)).astype(np.float32)
    run_main(mod, "--f_sky", FSKY, "--K", 12, "--noise", noise, "--coupled",
             "--test_sets", tmp_path, "--outdir", tmp_path)
    tag = f"nmt_fsky{FSKY}{'_noise5' if noise else ''}_K12_apo5_coupled"
    with open(tmp_path / f"{tag}.json") as h:
        r = json.load(h)
    assert np.mean(r["pct_calibrated"]) < (12 if noise == 0 else 25) < np.mean(r["pct_v4b"])
    assert np.all((np.array(r["pull_std"]) > 0.8) & (np.array(r["pull_std"]) < 1.8))


def test_healpy_mode_ordering(mod):
    """real_alm orders and normalizes the modes as spin2_basis does."""
    ell, YE, _ = spin2_basis(16, 47)
    k = 200
    alm = hp.map2alm_spin(YE[:, k].reshape(2, -1), 2, lmax=47)[0]
    out = mod.real_alm(alm)[4:]  # spin2_basis starts at l = 2
    assert np.argmax(np.abs(out)) == k and out[k] == pytest.approx(1, abs=0.02)
