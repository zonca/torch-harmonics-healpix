#!/usr/bin/env python3
"""How much of the optimal precision comes from the faint tail of the peaked spectrum?

Full sky: the exact posterior is diagonal in l, so it can be evaluated on simulated
spectra in seconds.  Writes the mean error of the posterior mean against the white
noise level, and the share of the Fisher information carried by multipoles whose
C_l is below a given fraction of the peak.
"""
import argparse
import json

import numpy as np

from benchmark.maps import peak_spectrum

ell = np.arange(2, 48)
nm = 2 * ell + 1
OMEGA = 4 * np.pi / 3072


def cl(p):
    """Benchmark spectrum on ``ell``, one column per peak position p."""
    return peak_spectrum(ell[:, None], np.atleast_1d(p))


def error(sigma, n=4000, seed=0):
    """Mean fractional error (%) of the posterior mean for white noise ``sigma`` per pixel, and its standard error."""
    rng, g = np.random.default_rng(seed), np.linspace(5, 20, 1501)
    t = rng.uniform(5, 20, n)
    c = (cl(t) + sigma**2 * OMEGA) * rng.chisquare(nm[:, None], (len(ell), n)) / nm[:, None]
    m = cl(g) + sigma**2 * OMEGA
    lnl = -0.5 * (nm @ np.log(m) + (nm[:, None] * c).T @ (1 / m))
    P = np.exp(lnl - lnl.max(1, keepdims=True))
    e = 100 * np.abs(P @ g / P.sum(1) - t) / t
    return float(e.mean()), float(e.std() / n**0.5)


def fisher_share(p, levels=(1e-1, 1e-2, 1e-3, 1e-4)):
    """Share of the noiseless Fisher information on p from multipoles with C_l below each level."""
    c = cl(p)[:, 0]
    f = nm / 2 * ((c - 1e-5) * (ell - p) / 25 / c) ** 2
    return {str(x): float(f[c < x].sum() / f.sum()) for x in levels}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = dict(error={str(s): error(s) for s in (0, 0.1, 0.3, 1, 2, 5, 10, 15)},
               fisher_share={str(p): fisher_share(p) for p in (7.5, 12.5, 17.5)})
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["error"]))
