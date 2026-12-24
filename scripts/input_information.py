#!/usr/bin/env python3
"""How much information on the parameters survives in the input layer of each network?

Both the SpectralCNN and the regression on the pseudo-spectra start from the harmonic
coefficients of the map computed in one pass, a = (4 pi / N_pix) Y^T d.  HEALPix pixels do not
make the harmonics exactly orthogonal, so bright multipoles leak into faint ones, a = B alm.  For
the noiseless full-sky maps of Test 2 this script computes the error of the best estimator that
is given only

  alm47  the coefficients up to l = 47: B is invertible, so this must equal the exact posterior
  alm32  the coefficients up to l = 32, the input of the SpectralCNN (exact posterior)
  cl47   their EE and BB spectra, the input of the regression (Gaussian likelihood with the exact
         mean and covariance, so the best estimator can only be better than this)

An error of a trained network above these values is lost in the training, not at the input.
The leakage couples few modes, which splits the covariance into small independent blocks.

Usage: python scripts/input_information.py --test_sets $TS --results results_v5
Writes RESULTS/input_information.json: {name: mean error in per cent}. About 3 minutes on 11 cores.
"""

import argparse
import json
import multiprocessing
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one process per core instead
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from numpy.polynomial.chebyshev import chebvander  # noqa: E402
from scipy.linalg import cholesky, solve_triangular  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from torch_harmonics_healpix.harmonic_basis import spin2_basis  # noqa: E402

NPIX, LMAX, LCUT = 3072, 47, 32
PEAKS = np.linspace(5, 20, 601)
NAMES = ("alm47", "alm32", "cl47")
P: dict = {}  # problem shared with the worker processes


def blocks(B, keep):
    """Independent groups of the rows ``keep`` of B: (rows, columns that they touch, submatrix)."""
    touch = (np.abs(B[keep]) > 1e-9).astype(np.float32)
    n, group = connected_components(touch @ touch.T > 0, directed=False)
    out = []
    for g in range(n):
        rows = keep[group == g]
        cols = np.flatnonzero((np.abs(B[rows]) > 1e-9).any(0))
        out.append((rows, cols, B[np.ix_(rows, cols)]))
    return out


def setup(Y, ell, maps):
    """Fill P for maps (n, 2 N_pix), with Y = (Y_E, Y_B) and the multipole of each mode of one field."""
    area = 4 * np.pi / (Y.shape[0] // 2)
    l2, nl = np.r_[ell, ell], np.tile(2 * np.arange(2, LMAX + 1) + 1.0, 2)
    B, a = area * Y.T @ Y, area * maps @ Y
    band = l2 - 2 + (LMAX - 1) * np.repeat([0, 1], len(ell))  # EE, then BB
    P.update(l2=l2, nl=nl, a=a, band=band, n_field=len(ell),
             blocks=[blocks(B, np.arange(len(l2))), blocks(B, np.flatnonzero(l2 <= LCUT))],
             pcl=np.stack([np.bincount(band, x**2, len(nl)) for x in a]) / nl)


def gauss(M, v):
    """Log-likelihood of the columns of v for the covariance M, up to a constant."""
    H = cholesky(M, lower=True, check_finite=False)
    return -0.5 * (solve_triangular(H, v, lower=True, check_finite=False) ** 2).sum(0) - np.log(np.diag(H)).sum()


def log_likelihoods(peaks):
    """The three log-likelihoods (3, maps) for one pair of peaks (E, B)."""
    p = np.repeat(peaks, P["n_field"])
    cl = np.exp(-(P["l2"] - p) ** 2 / 50) + 1e-5
    out, nb = np.zeros((3, len(P["a"]))), len(P["nl"])
    mean, cov = np.zeros(nb), np.zeros((nb, nb))
    for k in (0, 1):
        for rows, cols, R in P["blocks"][k]:
            M = (R * cl[cols]) @ R.T
            out[k] += gauss(M, P["a"][:, rows].T)
            if k == 0:  # moments of the spectra, as in calibrated_pseudo_cl.py
                G = np.zeros((nb, len(rows)))
                G[P["band"][rows], np.arange(len(rows))] = 1
                mean += G @ np.diag(M)
                cov += 2 * G @ M**2 @ G.T
    out[2] = gauss(cov / np.outer(P["nl"], P["nl"]), (P["pcl"] - mean / P["nl"]).T)
    return out


def posterior_means(K, processes):
    """Posterior means (3, maps, 2), with the likelihoods interpolated from K x K Chebyshev nodes."""
    x = np.cos(np.pi * (np.arange(K) + 0.5) / K)
    nodes = [(12.5 + 7.5 * e, 12.5 + 7.5 * b) for e in x for b in x]
    if processes > 1:
        with multiprocessing.get_context("fork").Pool(processes) as pool:
            lnl = np.array(pool.map(log_likelihoods, nodes, chunksize=2))
    else:
        lnl = np.array([log_likelihoods(q) for q in nodes])
    W = chebvander((PEAKS - 12.5) / 7.5, K - 1) @ np.linalg.inv(chebvander(x, K - 1))
    lnl = lnl.reshape(K, K, 3, -1)
    out = np.empty((3, lnl.shape[3], 2))
    for k in range(3):
        for i in range(lnl.shape[3]):
            g = W @ lnl[:, :, k, i] @ W.T
            g = np.exp(g - g.max())
            out[k, i] = g.sum(1) @ PEAKS / g.sum(), g.sum(0) @ PEAKS / g.sum()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_sets", required=True)
    p.add_argument("--results", default="results_v5")
    p.add_argument("--K", type=int, default=22, help="Chebyshev nodes per parameter")
    p.add_argument("--n_maps", type=int, default=1000)
    p.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 1) - 1))
    a = p.parse_args()
    with h5py.File(os.path.join(a.test_sets, "test2_cnn_fsky1.0.h5")) as h:
        maps, truth = h["maps"][:a.n_maps].astype(float), h["ell_ep_bp"][:a.n_maps].astype(float)
    ell, YE, YB = spin2_basis(16, LMAX)
    setup(np.hstack([YE, YB]), ell, maps.reshape(len(maps), -1))
    est = posterior_means(a.K, a.processes)
    err = {k: float(100 * np.mean(np.abs(e / truth - 1))) for k, e in zip(NAMES, est)}
    print({k: round(v, 3) for k, v in err.items()})
    with open(os.path.join(a.results, "input_information.json"), "w") as h:
        json.dump(dict(err, K=a.K, n_maps=a.n_maps), h, indent=1)


if __name__ == "__main__":
    main()
