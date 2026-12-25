"""exact_posterior.py against scipy, against the likelihood in harmonic space, and on simulated maps."""

import h5py
import numpy as np
import pytest
from astropy.io import fits
from scipy.stats import multivariate_normal

import exact_posterior
from benchmark.basis import scalar_basis, spin2_basis
from benchmark.maps import add_test_noise, sky_mask

from helpers import run_main


def test_likelihood_matches_scipy():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 9))
    S, X = A @ A.T, rng.standard_normal((6, 4))
    ref = multivariate_normal(np.zeros(6), S).logpdf(X.T)
    assert np.allclose(exact_posterior.lnl_nodes(S, X) - 3 * np.log(2 * np.pi), ref)


def test_chebyshev_interpolation():
    x, nod = exact_posterior.nodes(12)
    g = np.linspace(5, 20, 50)
    assert np.allclose(exact_posterior.interp(x, g) @ np.exp(nod / 10), np.exp(g / 10), atol=1e-9)


def test_posterior_summary_of_a_known_density():
    g = np.linspace(5, 20, 3001)
    m, sd, med = exact_posterior.summarize(3.0 * np.exp(-(g - 12) ** 2 / 2), g)
    assert (m, sd) == (pytest.approx(12, abs=1e-6), pytest.approx(1, abs=1e-3))
    # median of P / g minimizes the expected fractional error
    P = np.exp(-(g - 12) ** 2 / 2)
    cost = [np.sum(P * np.abs(t - g) / g) for t in g]
    assert med == pytest.approx(g[np.argmin(cost)], abs=0.01)


@pytest.mark.parametrize("noise,limit", [(1, 6.0), (5, 25.0)])
def test_exact_posterior_is_calibrated_on_the_cut_sky(test_sets, tmp_path, noise, limit):
    run_main(exact_posterior, "--test", 2, "--f_sky", 0.05, "--noise", noise, "--K", 14,
             "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / f"exact_t2_fsky0.05_noise{noise}_K14_reg0.0001.npz")
    pull = (z["mean"] - z["truth"]) / z["sd"]
    assert abs(pull.mean()) < 0.3  # 160 estimates: standard error 0.08
    assert 0.8 < pull.std() < 1.2  # standard error 0.06
    assert (100 * np.abs(z["mean"] / z["truth"] - 1)).mean() < limit


def test_exact_posterior_at_another_resolution(test_sets, tmp_path):
    run_main(exact_posterior, "--test", 2, "--f_sky", 0.5, "--noise", 0.5, "--nside", 8, "--K", 14,
             "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "exact_t2_fsky0.5_noise0.5_nside8_K14_reg0.0001.npz")
    pull = (z["mean"] - z["truth"]) / z["sd"]
    assert abs(pull.mean()) < 0.35 and 0.8 < pull.std() < 1.2  # 200 estimates
    assert z["mean"].min() > 2.5 and z["mean"].max() < 10 and (100 * np.abs(z["mean"] / z["truth"] - 1)).mean() < 10


def test_exact_posterior_full_sky_matches_the_harmonic_route(test_sets, tmp_path):
    """On the full sky the same posterior follows from least-squares a_lm, without a pixel covariance.

    The a_lm have covariance diag(C_l) + sigma^2 (Y^T Y)^-1.  The second term is not
    proportional to the identity: pixelization raises the noise at l > 30.
    """
    run_main(exact_posterior, "--test", 1, "--noise", 5, "--K", 10, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "exact_t1_fsky1_noise5_K10_reg0.0001.npz")
    with h5py.File(test_sets / "test1_cnn_noise5.h5") as h:
        d = h["maps"][:].T
    ell, Y = scalar_basis(16, 47)
    N = np.linalg.inv(Y.T @ Y)
    alm = N @ (Y.T @ d)
    x, nod = exact_posterior.nodes(10)
    lnl = np.array([exact_posterior.lnl_nodes(np.diag(exact_posterior.peak(ell, p)) + 25 * N, alm) for p in nod])
    g = np.linspace(5, 20, 3001)
    G = exact_posterior.interp(x, g) @ lnl
    P = np.exp(G - G.max(0))
    assert np.allclose((g @ P) / P.sum(0), z["mean"][:, 0], atol=2e-3)


def test_exact_posterior_tau(test_sets, tmp_path):
    run_main(exact_posterior, "--test", 3, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "exact_t3_fsky1_noise0_K20_reg0.0001.npz")
    pull = (z["mean"] - z["truth"]) / z["sd"]
    assert abs(pull.mean()) < 0.5 and 0.7 < pull.std() < 1.35
    # the same posterior from the two spectra; without the B modes it would be different
    with fits.open(test_sets / "test3_tau_grid.fits") as h:
        tau, spectra = h["TAU_VALUES"].data, [h[k].data[:, 2:].astype(float) for k in ("CL_EE", "CL_BB")]
    with h5py.File(test_sets / "test3_cnn.h5") as h:
        d = h["maps"][:].reshape(60, -1).T
    ell, *Y = spin2_basis(16, 47)
    alm = np.split(np.linalg.solve(np.hstack(Y).T @ np.hstack(Y), np.hstack(Y).T @ d), 2)
    cl = np.array([[(a[ell == q] ** 2).mean(0) for q in range(2, 48)] for a in alm]).transpose(2, 0, 1)
    o, nu = np.argsort(tau), 2 * np.arange(2, 48) + 1
    lnl = [-0.5 * ((nu * cl[:, k]) @ (1 / s[o]).T + np.log(s[o]) @ nu) for k, s in enumerate(spectra)]
    w = np.gradient(tau[o])

    def mean(q):
        p = np.exp(q - q.max(1, keepdims=True)) * w
        return (p @ tau[o]) / p.sum(1)

    away = lambda q: np.sqrt((((mean(q) - z["mean"][:, 0]) / z["sd"][:, 0]) ** 2).mean())
    both, without_b = away(lnl[0] + lnl[1]), away(lnl[0])
    assert both < 1e-6 and without_b > 0.2, (both, without_b)


def test_exact_posterior_exchanges_e_and_b(polarization, tmp_path, monkeypatch):
    """(Q, U) -> (-U, Q) exchanges E and B."""
    class NoExtraNoise:
        standard_normal = staticmethod(np.zeros)

    x, par, out = polarization[0][:32], polarization[1][:32], []
    x = x + np.random.default_rng(4).standard_normal(x.shape)
    for name, maps, p in (("a", x, par), ("b", np.stack([-x[:, 1], x[:, 0]], 1), par[:, ::-1])):
        (tmp_path / name).mkdir()
        with h5py.File(tmp_path / name / "test2_cnn_fsky0.05.h5", "w") as h:
            h["maps"], h["ell_ep_bp"], h["mask"] = maps, p, sky_mask(0.05).astype(np.float32)
        # the unit noise is already in the maps: the script must only account for it
        with monkeypatch.context() as mp:
            mp.setattr(exact_posterior.np.random, "default_rng", lambda seed: NoExtraNoise)
            run_main(exact_posterior, "--test", 2, "--f_sky", 0.05, "--K", 10, "--reg", 1.0, "--test_sets", tmp_path / name,
                     "--outdir", tmp_path / name)
        out.append(np.load(tmp_path / name / "exact_t2_fsky0.05_noise0_K10_reg1.npz")["mean"])
    assert np.allclose(out[0], out[1][:, ::-1], atol=1e-6)


def test_exact_posterior_tau_with_mask_and_noise(test_sets, tmp_path):
    """Against scipy on a regular grid of tau. The toy spectra, and so the covariance, are linear in tau^2."""
    run_main(exact_posterior, "--test", 3, "--f_sky", 0.1, "--noise", 0.05, "--K", 12, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "exact_t3_fsky0.1_noise0.05_K12_reg0.0001.npz")
    with fits.open(test_sets / "test3_tau_grid.fits") as h:
        tau, ee, bb = (h[k].data.astype(float) for k in ("TAU_VALUES", "CL_EE", "CL_BB"))
    with h5py.File(test_sets / "test3_cnn.h5") as h:
        d, truth = h["maps"][:], h["tau_spectrum_index"][:, 0]
    seen = sky_mask(0.1)
    x = add_test_noise(d, 0.05)[..., seen].reshape(len(d), -1)
    ell, YE, YB = spin2_basis(16, 47, tuple(np.where(np.r_[seen, seen])[0]))
    a, b = tau.argmin(), tau.argmax()
    Sa, Sb = ((YE * ee[i, ell]) @ YE.T + (YB * bb[i, ell]) @ YB.T for i in (a, b))
    slope, g = (Sb - Sa) / (tau[b] ** 2 - tau[a] ** 2), np.linspace(0.03, 0.08, 101)
    noise = 0.05**2 * np.eye(len(Sa))
    lnl = np.array([multivariate_normal(cov=Sa + (t**2 - tau[a] ** 2) * slope + noise).logpdf(x) for t in g])
    P = np.exp(lnl - lnl.max(0))
    P[[0, -1]] /= 2  # trapezoidal rule
    assert np.allclose((g @ P) / P.sum(0), z["mean"][:, 0], atol=0.01 * z["sd"].mean())
    assert np.allclose(z["truth"][:, 0], truth) and np.corrcoef(z["mean"][:, 0], truth)[0, 1] > 0.9
