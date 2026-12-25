#!/usr/bin/env python3
"""Exact posterior of the parameters of the three tests, on the archived test maps.

The maps are Gaussian, so their likelihood is known in closed form
at the pixel level, including on the cut sky:

    -2 ln L(theta) = d^T S(theta)^-1 d + ln det S(theta),
    S(theta) = sum_l C_l(theta) P_l + sigma^2 I ,

restricted to the observed pixels.  Nothing is approximated about the mask or
E/B mixing.  With the uniform prior used to draw the test maps the posterior
mean is the minimum-mean-square-error estimator, i.e. the best any network
trained with an MSE loss can do on average.

ln L is evaluated on Chebyshev nodes and interpolated (it is analytic in the
peak positions).  Noiseless band-limited maps have more pixels than degrees of
freedom, so S is regularized with white noise of rms ``--reg`` added to BOTH
the maps and the covariance; it is about 500 times below the rms of the faintest
signal modes.
"""

import argparse
import json
import os
import time

import h5py
import numpy as np
from astropy.io import fits
from scipy.linalg import solve_triangular

from benchmark.basis import scalar_basis, spin2_basis
from benchmark.maps import LMAX, NSIDE, PEAK_RANGE, TAU_RANGE, add_test_noise, peak_range, sky_mask, test2_file
from benchmark.maps import peak_spectrum as peak


def lnl_nodes(S, X):
    """Gaussian ln L, up to a constant, of the columns of X for the pixel covariance S."""
    c = np.linalg.cholesky(S)
    w = solve_triangular(c, X, lower=True, check_finite=False)
    return -0.5 * (w**2).sum(0) - np.log(np.diag(c)).sum()


def nodes(K, lo=5.0, hi=20.0):
    """K Chebyshev nodes, on [-1, 1] and mapped to [lo, hi]."""
    x = np.cos(np.pi * (np.arange(K) + 0.5) / K)
    return x, 0.5 * (lo + hi) + 0.5 * (hi - lo) * x


def interp(x, g, lo=5.0, hi=20.0):
    """Matrix from function values at the Chebyshev nodes x to values on the grid g in [lo, hi]."""
    K = len(x)
    V = np.polynomial.chebyshev.chebvander
    return V((2 * g - lo - hi) / (hi - lo), K - 1) @ np.linalg.inv(V(x, K - 1))


def summarize(P, g):
    """Posterior mean, sd, and the minimizer of the mean fractional error.

    P is the unnormalized posterior on the grid g.  The last value is the median of
    P / g, which minimizes the expected |est - true| / true quoted in the paper.
    """
    P = P / P.sum()
    m = P @ g
    c = np.cumsum(P / g)
    return m, np.sqrt(P @ (g - m) ** 2), np.interp(0.5, c / c[-1], g)


def one_parameter(covariance, X, K, lo, hi):
    """Posterior of one parameter, uniform in [lo, hi], for the maps in the columns of X: summarize() and the mode."""
    x, nod = nodes(K, lo, hi)
    L = np.array([lnl_nodes(covariance(q), X) for q in nod])
    g = np.linspace(lo, hi, 3001)
    G = interp(x, g, lo, hi) @ L
    est = np.array([[summarize(np.exp(G[:, k] - G[:, k].max()), g)] for k in range(X.shape[1])])
    return est, g[G.argmax(0)][:, None]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--f_sky", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.0, help="white noise rms per pixel")
    p.add_argument("--nside", type=int, default=NSIDE, help="resolution, for Test 2")
    p.add_argument("--K", type=int, default=20, help="Chebyshev nodes per parameter; the paper uses 32")
    p.add_argument("--reg", type=float, default=1e-4, help="rms of the regularizing white noise")
    p.add_argument("--test_sets", required=True)
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    if a.nside != NSIDE and a.test != 2:
        p.error("another resolution is only for Test 2")
    t0 = time.time()
    rng = np.random.default_rng(7)
    sig = float(np.hypot(a.noise, a.reg))

    if a.test == 1:
        with h5py.File(f"{a.test_sets}/test1_cnn_noise{a.noise:g}.h5") as h:
            X, truth = h["maps"][:].T, h["ell_p"][:].astype(float)[:, None]
        X = X + a.reg * rng.standard_normal(X.shape)
        ell, Y = scalar_basis(NSIDE, LMAX)
        est, mode = one_parameter(lambda q: (Y * peak(ell, q)) @ Y.T + sig**2 * np.eye(len(Y)), X, a.K, *PEAK_RANGE)
    elif a.test == 2:
        with h5py.File(f"{a.test_sets}/{test2_file(a.f_sky, a.nside)}") as h:
            d, truth, mask = h["maps"][:], h["ell_ep_bp"][:].astype(float), h["mask"][:] > 0
        d = add_test_noise(d, a.noise)
        obs = np.where(np.r_[mask, mask])[0]
        X = d.reshape(len(d), -1).T[obs]
        X = X + a.reg * rng.standard_normal(X.shape)
        ell, YE, YB = spin2_basis(a.nside, 3 * a.nside - 1, tuple(obs))
        lo, hi = peak_range(a.nside)
        x, nod = nodes(a.K, lo, hi)
        SE = [(YE * peak(ell, q, a.nside)) @ YE.T + sig**2 * np.eye(len(obs)) for q in nod]
        SB = [(YB * peak(ell, q, a.nside)) @ YB.T for q in nod]
        L = np.array([[lnl_nodes(E + B, X) for B in SB] for E in SE])
        g = np.linspace(lo, hi, 1501)
        V = interp(x, g, lo, hi)
        est, mode = np.empty((X.shape[1], 2, 3)), np.empty((X.shape[1], 2))
        for k in range(X.shape[1]):
            G = V @ L[:, :, k] @ V.T
            i, j = np.unravel_index(G.argmax(), G.shape)
            mode[k] = g[i], g[j]
            P = np.exp(G - G[i, j])
            est[k, 0], est[k, 1] = summarize(P.sum(1), g), summarize(P.sum(0), g)
    else:
        with h5py.File(f"{a.test_sets}/test3_cnn.h5") as h:
            d, truth = add_test_noise(h["maps"][:], a.noise), h["tau_spectrum_index"][:, :1]
        with fits.open(f"{a.test_sets}/test3_tau_grid.fits") as h:
            tau, ee, bb = (h[k].data.astype(float) for k in ("TAU_VALUES", "CL_EE", "CL_BB"))
        o = np.argsort(tau)
        tau, ee, bb = tau[o], ee[o, :LMAX + 1], bb[o, :LMAX + 1]
        mask = sky_mask(a.f_sky)
        obs = np.where(np.r_[mask, mask])[0]
        ell, YE, YB = spin2_basis(NSIDE, LMAX, tuple(obs))
        Y, X = np.hstack([YE, YB]), d.reshape(len(d), -1).T[obs]
        if mask.all() and a.noise == 0:  # least-squares alm are exact, and the likelihood is diagonal in E and B
            alm = np.linalg.solve(Y.T @ Y, Y.T @ X)  # well conditioned: the normal equations lose nothing
            s = np.array([(x[ell == q] ** 2).sum(0) for x in np.split(alm, 2) for q in range(2, LMAX + 1)])
            n = np.tile(2 * np.arange(2, LMAX + 1) + 1, 2)
            g, c = tau, np.hstack([ee[:, 2:], bb[:, 2:]])
            G = -0.5 * ((1 / c) @ s + (np.log(c) @ n)[:, None])
            w = np.gradient(g)[:, None]  # uniform prior on an irregular grid
            est = np.array([[summarize(np.exp(G[:, k] - G[:, k].max()) * w[:, 0], g)] for k in range(len(d))])
            mode = g[G.argmax(0)][:, None]
        else:
            def spectra(q):  # C_l of each column of Y, between the rows of the grid, which are 1e-5 apart
                return np.concatenate([np.array([np.interp(q, tau, c[:, k]) for k in range(LMAX + 1)])[ell] for c in (ee, bb)])
            X = X + a.reg * rng.standard_normal(X.shape)
            est, mode = one_parameter(lambda q: (Y * spectra(q)) @ Y.T + sig**2 * np.eye(len(Y)), X, a.K, *TAU_RANGE)

    mean, sd, med = est[:, :, 0], est[:, :, 1], est[:, :, 2]
    pct = lambda e: (100 * np.abs(e - truth) / truth)
    pull = (mean - truth) / sd
    nside = "" if a.nside == NSIDE else f"_nside{a.nside}"
    tag = f"exact_t{a.test}_fsky{a.f_sky:g}_noise{a.noise:g}{nside}_K{a.K}_reg{a.reg:g}"
    res = dict({k: v for k, v in vars(a).items() if k not in ("test_sets", "outdir")}, pct_mean_est=pct(mean).mean(0).tolist(),
               pct_mean_est_sem=(pct(mean).std(0) / len(mean)**0.5).tolist(),
               pct_mode=pct(mode).mean(0).tolist(), pct_min_frac=pct(med).mean(0).tolist(),
               median_pct=np.median(pct(mean), 0).tolist(), pull_mean=pull.mean(0).tolist(),
               pull_std=pull.std(0).tolist(), seconds=time.time() - t0)
    os.makedirs(a.outdir, exist_ok=True)
    np.savez_compressed(f"{a.outdir}/{tag}.npz", truth=truth, mean=mean, sd=sd, med=med, mode=mode)
    with open(f"{a.outdir}/{tag}.json", "w") as f:
        json.dump(res, f, indent=1)
    f3 = lambda v: "/".join(f"{q:.3f}" for q in v)
    print(f"{tag}: posterior mean {f3(res['pct_mean_est'])}%  MAP {f3(res['pct_mode'])}%  "
          f"min-frac {f3(res['pct_min_frac'])}%  pull {f3(res['pull_mean'])} +- {f3(res['pull_std'])} "
          f"[{res['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
