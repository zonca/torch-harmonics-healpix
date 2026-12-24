#!/usr/bin/env python3
"""Do the networks fail because they miss the faint multipoles? A test map by map.

On the noiseless full-sky maps of Test 2, noise hides the multipoles where the spectrum is
faint.  If a network does not use them, its error on each map must follow the error that the
optimal estimator makes on the same map when noise hides them.  This script computes the exact
posterior mean with noise added to the maps, averages it over noise realizations so that only
the effect of the sky remains, and correlates its error with that of each network.  It also
correlates the errors of the seeds of a network: errors common to all the seeds are not due to
the randomness of the training.

Usage: python scripts/error_origin.py --test_sets $TS --results results_v5
Writes RESULTS/error_origin.json: {"network": {name: {"exact": r, "noise": {sigma: r}, "seeds": r}}}.
"""

import argparse
import glob
import json
import os
import re
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from torch_harmonics_healpix.harmonic_basis import spin2_basis  # noqa: E402

LMAX, SIGMAS = 47, (1, 2, 3, 5)
PEAKS = np.linspace(5, 20, 401)


def harmonic_coefficients(qu, nside=16):
    """E and B coefficients (2, modes, maps) of band-limited full-sky maps, and their multipoles."""
    ell, YE, YB = spin2_basis(nside, LMAX)
    Y = np.hstack([YE, YB])
    a = np.linalg.solve(Y.T @ Y, Y.T @ qu.reshape(len(qu), -1).T)
    return ell, np.stack(np.split(a, 2))


def posterior_mean(ell, alm, sigma, rng, n_real=1, nside=16):
    """Exact posterior mean (maps, 2) with noise of rms sigma per pixel, averaged over noise realizations."""
    N = sigma**2 * 4 * np.pi / (12 * nside**2)
    els = np.arange(2, LMAX + 1)
    M = np.exp(-(els[:, None] - PEAKS) ** 2 / 50) + 1e-5 + N
    norm = -0.5 * (2 * els + 1.0) @ np.log(M)
    out = np.zeros((alm.shape[2], 2))
    for _ in range(n_real):
        x = alm + np.sqrt(N) * rng.standard_normal(alm.shape)
        power = np.stack([(x[:, ell == q] ** 2).sum(1) for q in els])  # (multipoles, E/B, maps)
        lnl = -0.5 * np.tensordot(power, 1 / M, (0, 0)) + norm
        w = np.exp(lnl - lnl.max(-1, keepdims=True))
        out += (w @ PEAKS / w.sum(-1)).T / n_real
    return out


def correlation(x, y):
    """Correlation of the errors on the 1000 maps, averaged over the E and B peaks."""
    return float(np.mean([np.corrcoef(x[:, i], y[:, i])[0, 1] for i in (0, 1)]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_sets", required=True)
    p.add_argument("--results", default="results_v5")
    p.add_argument("--n_real", type=int, default=16, help="noise realizations")
    a = p.parse_args()
    with h5py.File(os.path.join(a.test_sets, "test2_cnn_fsky1.0.h5")) as h:
        qu, truth = h["maps"][:].astype(float), h["ell_ep_bp"][:].astype(float)
    ell, alm = harmonic_coefficients(qu)
    rng = np.random.default_rng(0)
    exact = posterior_mean(ell, alm, 0, rng) - truth
    noisy = {s: posterior_mean(ell, alm, s, rng, a.n_real) - truth for s in SIGMAS}
    runs: dict = {}
    for f in sorted(glob.glob(os.path.join(a.results, "pred", "t2_*_fsky1_noise0_seed*_pred.npz"))):
        z = np.load(f)
        assert np.allclose(z["test_true"], truth, atol=1e-5), f
        runs.setdefault(re.match(r"t2_(\w+)_fsky", os.path.basename(f))[1], []).append(z["test_pred"] - truth)
    out = {}
    for k, e in runs.items():
        out[k] = {"exact": float(np.mean([correlation(x, exact) for x in e])),
                  "noise": {str(s): float(np.mean([correlation(x, noisy[s]) for x in e])) for s in SIGMAS},
                  "seeds": float(np.mean([correlation(e[i], e[j]) for i in range(len(e)) for j in range(i)] or [np.nan])),
                  "n_seeds": len(e)}
        print(k, {q: np.round(v, 2) if not isinstance(v, dict) else {s: round(r, 2) for s, r in v.items()} for q, v in out[k].items()})
    err = float(100 * np.mean(np.abs(exact) / truth))
    print(f"error of the exact posterior: {err:.2f}%")
    with open(os.path.join(a.results, "error_origin.json"), "w") as h:
        json.dump({"exact_error": err, "network": out}, h, indent=1)


if __name__ == "__main__":
    main()
