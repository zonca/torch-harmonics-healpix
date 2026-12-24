#!/usr/bin/env python3
"""How much of the error of each network depends only on the orientation of the sky?

A rotation of a full-sky map changes neither its spectra nor its likelihood, so the optimal estimate
is the same for every orientation. If the estimate of a network changes, part of its error comes from the
orientation. This includes a small effect of the pixels: the harmonic coefficients computed in one pass
contain some leakage from bright to faint multipoles, which depends on the orientation. This script rotates each full-sky, noiseless test map of Test 2 at random, applies the
trained networks to all the orientations, and compares the variance of the estimates of one map with their
mean squared error. It also gives the error of the average over the orientations.

The maps are band-limited: their harmonic coefficients are recovered by least squares, rotated, and
turned into maps again, without interpolation.

Usage: python paper/rotations.py --test_sets $TS --weights DIR [--results paper/results]
  --weights   directory with the networks of train.py, NAME.pt; NAME.json is read from the same place
Writes RESULTS/rotations.json. Minutes on a GPU.
"""

import argparse
import glob
import json
import os
import re

import h5py
import healpy as hp
import numpy as np
import torch

import train
from benchmark.basis import spin2_basis
from benchmark.maps import LMAX, NSIDE


def rotate(maps, n, seed=0):
    """Each map (Q and U) in n random orientations, (n, maps, 2, npix); the first one is not rotated."""
    ell, YE, YB = spin2_basis(NSIDE, LMAX)
    Y = np.hstack([YE, YB])
    coefficients = np.linalg.solve(Y.T @ Y, Y.T @ maps.reshape(len(maps), -1).T.astype(float))
    # order of the real modes of spin2_basis: l = 2, 3, ...; for each l m = 0, then real and imaginary part of m = 1, 2, ...
    ls, ms = hp.Alm.getlm(LMAX)
    start = ls**2 - 4
    use = ls >= 2
    alm = np.zeros((len(maps), 2, len(ls)), complex)
    for k, c in enumerate(np.split(coefficients, 2)):
        real, imag = c[(start + np.maximum(2 * ms - 1, 0))[use]], c[(start + 2 * ms)[use]]
        alm[:, k, use] = np.where(ms[use] == 0, real.T, (real.T + 1j * imag.T) / 2**0.5)
    rng, out = np.random.default_rng(seed), np.empty((n, *maps.shape), np.float32)
    for r in range(n):
        for i, a in enumerate(alm):
            a = a.copy()
            if r:  # uniform on the rotation group
                angles = rng.uniform(0, 2 * np.pi), np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi)
                for q in a:
                    hp.rotate_alm(q, *angles)
            out[r, i] = hp.alm2map_spin(a, NSIDE, 2, LMAX)
    return out


def orientation(estimates, truth):
    """Statistics of estimates (orientation, map, parameter)."""
    n = len(estimates)
    mean = estimates.mean(0)
    scatter = estimates.var(0, ddof=1)
    return dict(error=float(train.percent_error(estimates, truth).mean()),  # one orientation, per cent
                averaged=float(train.percent_error(mean, truth).mean()),  # mean of n orientations
                share=float(scatter.mean() / ((estimates - truth) ** 2).mean()), n=n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_sets", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--results", default="paper/results")
    p.add_argument("--n", type=int, default=8, help="number of orientations")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with h5py.File(os.path.join(a.test_sets, "test2_cnn_fsky1.0.h5")) as h:
        maps, truth = h["maps"][:], h["ell_ep_bp"][:].astype(float)
    x = torch.from_numpy(rotate(maps, a.n))
    print("a map rotated by nothing changes by", float(np.abs(x[0].numpy() - maps).max() / np.abs(maps).max()))
    seeds: dict = {}
    for f in sorted(glob.glob(os.path.join(a.weights, "t2_*_fsky1_noise0_seed*.pt"))):
        name, seed = re.fullmatch(r"t2_(\w+)_fsky1_noise0_seed(\d+).pt", os.path.basename(f)).groups()
        arch, protocol = name.split("_")
        net = train.build(arch, 2, torch.ones(maps.shape[-1]), 2).to(device).eval()
        net.load_state_dict(torch.load(f, map_location=device, weights_only=True))
        offset, scale = (0, 1) if protocol == "kt19" else (12.5, 15 / 12**0.5)
        with torch.no_grad():
            y = [net(net.features(q) if arch == "regression" else q).cpu().numpy() for q in x.flatten(0, 1).to(device).split(256)]
        estimates = np.concatenate(y).reshape(a.n, *truth.shape).astype(float) * scale + offset
        seeds.setdefault(name, {})[seed] = orientation(estimates, truth)
        with open(f[:-3] + ".json") as h:
            stored = np.mean(json.load(h)["test_error"])
        first = train.percent_error(estimates[0], truth).mean()
        if abs(first / stored - 1) > 0.01:
            raise RuntimeError(f"{f}: error {first:.3f}% on the maps that are not rotated, but {stored:.3f}% after the training")
    out = {name: dict({k: float(np.mean([d[k] for d in s.values()])) for k in ("error", "averaged", "share")}, n_seeds=len(s), n=a.n)
           for name, s in seeds.items()}
    with open(os.path.join(a.results, "rotations.json"), "w") as h:
        json.dump(out, h, indent=1)
    for name, d in out.items():
        print(f"{name:20s} error {d['error']:.2f}%, {d['averaged']:.2f}% averaged over {a.n} orientations; {100 * d['share']:.0f}% of the squared error")


if __name__ == "__main__":
    main()
