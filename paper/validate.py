#!/usr/bin/env python3
"""Validate the archived maps, the simulator, and every stored result of the paper.

The unit tests check the code on toy data.  This script checks the real files, with
statements that hold whatever the code does:

maps     Divided by the square root of their theoretical spectrum, the harmonic
         coefficients of a map are independent standard normal numbers.  This is
         tested multipole by multipole for the archived maps and for the maps that
         ``train.Simulator`` draws, with the same function, so a wrong
         spectrum, amplitude, band limit, noise level, or label shows up.
labels   Uniform, uncorrelated, not repeated, identical in all the files that use them.
exact    A posterior mean m has errors that average to zero given m, with the size
         that the posterior claims; more sky and less noise can only help; on the full
         sky the error agrees with a Monte Carlo that never builds a map.
runs     Settings, learning rate, epochs, number of maps, and stored errors follow the
         protocols of the paper; no two runs share their predictions.
bound    The error of the exact posterior mean is uncorrelated with every function
         of the map: E[(theta - m)(f - m)] = 0.  A network that violates this has seen
         something that it should not have, or the reference is wrong.
summary  Errors recomputed here from the predictions equal summary.json.
origin   error_origin.json and rotations.json were made from these networks, all of their seeds,
         and from this exact posterior.

Prints one line per group and every failure; exits with 1 if anything fails.
With --complete a missing configuration is a failure too.

Usage: python paper/validate.py --test_sets DIR [--results paper/results] [--complete]
"""

import argparse
import glob
import json
import os
import re
import sys

import h5py
import healpy as hp
import numpy as np

from benchmark.basis import _modes, scalar_basis, spin2_basis
from benchmark.maps import add_test_noise

NSIDE, LMAX, SIGMA_P = 16, 47, 5.0
# the settings quoted in the paper, written independently of train.py
N_TRAIN, N_VAL = 100000, 10000
RECIPE = {"spectral": dict(epochs=60, batch=256, lr=2e-3), "general": dict(epochs=60, batch=256, lr=2e-3),
          "nnhealpix": dict(epochs=400, batch=32, lr=1e-3), "regression": dict(epochs=60, batch=256, lr=2e-3)}
KT19 = dict(epochs=150, batch=32, lr=1e-3, patience=5, stop=20)
LIMIT = 5.0  # standard errors; the script makes about 10^4 comparisons


class Report:
    """Collects the outcome of the checks, by group."""

    def __init__(self):
        self.count, self.worst, self.failed = {}, {}, []

    def check(self, group, what, ok, value=""):
        """Record one yes/no check."""
        self.count[group] = self.count.get(group, 0) + 1
        if not ok:
            self.failed.append(f"{group}: {what} {value}".rstrip())

    def sigma(self, group, what, z, limit=LIMIT):
        """Record one check on a number that should be standard normal."""
        z = float(z)
        if not abs(z) <= abs(self.worst.get(group, (0.0, ""))[0]):
            self.worst[group] = (z, what)
        self.check(group, what, abs(z) < limit, f"{z:+.1f} sigma")

    def show(self):
        for g, n in self.count.items():
            w = f", largest deviation {self.worst[g][0]:+.1f} sigma ({self.worst[g][1]})" if g in self.worst else ""
            print(f"{'FAIL' if any(f.startswith(g + ':') for f in self.failed) else 'ok':4s} {g}: {n} checks{w}")
        for f in self.failed:
            print("  FAILED", f)


# ------------------------------------------------------------------------------ maps

def resolution(name):
    """N_side of a configuration or of a run; it is in the name if it is not 16."""
    m = re.search(r"_nside(\d+)", name)
    return int(m[1]) if m else NSIDE


def peak(ell, p, nside=NSIDE):
    """Spectrum of Tests 1 and 2, written independently of the other scripts. Its scales are proportional to N_side."""
    return np.exp(-0.5 * ((ell - p) / (SIGMA_P * nside / 16)) ** 2) + 1e-5


class Harmonics:
    """Least-squares harmonic coefficients of full-sky maps, and their noise variance.

    With dense matrices at N_side = 16. They would be too large at 32: there the solution is iterative, 0.3 s for each map,
    for noiseless polarization only.
    """

    def __init__(self, pol, nside=NSIDE, dense=True):
        self.nside, self.lmax, self.analysis = nside, 3 * nside - 1, None
        if not dense:
            ell, m, self.unit = map(np.array, zip(*_modes(self.lmax, 2)))
            self.ell, self.field, self.index = np.tile(ell, 2), np.repeat([0, 1], len(ell)), hp.Alm.getidx(self.lmax, ell, m)
            self.noise = np.zeros(len(self.ell))
            return
        if pol:
            ell, YE, YB = spin2_basis(nside, self.lmax)
            self.ell, self.field, self.Y = np.tile(ell, 2), np.repeat([0, 1], len(ell)), np.hstack([YE, YB])
        else:
            self.ell, self.Y = scalar_basis(nside, self.lmax)
            self.field = np.zeros(len(self.ell), int)
        N = np.linalg.inv(self.Y.T @ self.Y)
        self.noise, self.analysis = np.diag(N), N @ self.Y.T

    def __call__(self, maps):
        """Coefficients [mode, map] and rms of what is left of each map outside the band limit."""
        if self.analysis is None:
            a, rest = [], []
            for q, u in np.asarray(maps, float):
                alm = hp.map2alm_lsq([0 * q, q, u], self.lmax, self.lmax, tol=1e-12, maxiter=100)[0]
                rest.append(((hp.alm2map(alm, self.nside, self.lmax, pixwin=False)[1:] - np.array([q, u])) ** 2).mean() ** 0.5)
                a.append(np.concatenate([(c[self.index] * self.unit.conj()).real / np.abs(self.unit) ** 2 for c in alm[1:]]))
            return np.array(a).T, np.array(rest)
        x = np.asarray(maps, float).reshape(len(maps), -1).T
        a = self.analysis @ x
        dof = 1 - self.Y.shape[1] / self.Y.shape[0]
        return a, np.sqrt(((x - self.Y @ a) ** 2).mean(0) / dof)


def check_maps(rep, name, harm, maps, cl, sigma):
    """Whitened harmonic coefficients of full-sky maps against standard normal numbers.

    cl is the theoretical variance [mode, map] of each coefficient and sigma the noise rms.
    """
    g = "maps " + name
    a, rest = harm(maps)
    n = a.shape[1]
    if sigma > 0:
        rep.sigma(g, "noise rms", ((rest / sigma).mean() - 1) / ((rest / sigma).std() / n**0.5))
    else:
        rep.check(g, "power beyond the band limit", rest.max() < (1e-5 if harm.nside == NSIDE else 1e-4) * np.abs(maps).max(), f"{rest.max():.1e}")
    z = a / np.sqrt(cl + sigma**2 * harm.noise[:, None])
    scores = []
    for f in np.unique(harm.field):
        for q in np.unique(harm.ell[cl.max(1) > 0]):
            w = z[(harm.ell == q) & (harm.field == f)]
            s = ((w**2).mean() - 1) / (2 / w.size) ** 0.5
            rep.sigma(g, f"power of {'EB'[f]} at l = {q}", s)
            scores.append(s)
            rep.sigma(g, f"mean of {'EB'[f]} at l = {q}", w.mean() * w.size**0.5)
    # many small deviations of the same origin, invisible one by one
    rep.sigma(g, "scatter of the power over l", (np.mean(np.square(scores)) - 1) * (len(scores) / 2) ** 0.5)
    good = z[cl.max(1) > 0]
    rep.sigma(g, "total power", ((good**2).mean() - 1) / (2 / good.size) ** 0.5)
    rep.sigma(g, "kurtosis", ((good**4).mean() - 3 * (good**2).mean() ** 2) / (24 / good.size) ** 0.5)
    if harm.field.any():
        k = harm.field[cl.max(1) > 0]
        rep.sigma(g, "EB correlation", (good[k == 0] * good[k == 1]).sum() / (k == 0).sum() ** 0.5 / n**0.5)
    c = good.T @ good / len(good) ** 0.5
    np.fill_diagonal(c, 0)
    rep.check(g, "correlated maps", np.abs(c).max() < 7.5, f"{np.abs(c).max():.1f} sigma")


def check_labels(rep, name, lab, lo, hi):
    """Labels uniform in [lo, hi], without repetitions, E and B independent."""
    g, n = "labels " + name, len(lab)
    for k in range(lab.shape[1]):
        u = np.sort((lab[:, k] - lo) / (hi - lo))
        d = np.abs(u - (np.arange(n) + 0.5) / n).max() * n**0.5
        rep.check(g, "uniform", d < 2.3 and u[0] >= 0 and u[-1] <= 1, f"Kolmogorov distance {d:.2f}")  # p = 5e-5
    if hi > 1:
        rep.check(g, "no repetitions", len(np.unique(lab)) > 0.999 * lab.size)
    if lab.shape[1] == 2:
        rep.sigma(g, "E and B labels uncorrelated", np.corrcoef(lab.T)[0, 1] * n**0.5)


def tau_spectra(root):
    """Values of tau and spectra [2, spectrum, l] of the Test 3 grid."""
    from astropy.io import fits
    with fits.open(os.path.join(root, "test3_tau_grid.fits")) as h:
        return h["TAU_VALUES"].data.astype(float), np.array([h[k].data.astype(float) for k in ("CL_EE", "CL_BB")])


def expected(harm, test, lab, spectra=None):
    """Theoretical variance [mode, map] of the coefficients; lab is the grid index in Test 3."""
    if test == 3:
        return np.where((harm.field == 0)[:, None], spectra[0][lab][:, harm.ell].T, spectra[1][lab][:, harm.ell].T)
    return peak(harm.ell[:, None], lab[:, harm.field].T, harm.nside)


def archive(root):
    """Yield (name, test, noise, maps, labels) of the archived CNN test sets, and the labels used by the runs."""
    for n in (0, 5, 10, 15):
        f = os.path.join(root, f"test1_cnn_noise{n}.h5")
        if os.path.exists(f):
            with h5py.File(f) as h:
                yield f"t1_fsky1_noise{n}", 1, n, h["maps"][:], h["ell_p"][:].reshape(-1, 1).astype(float)
    for f in ("1.0", "0.5", "0.2", "0.1", "0.05"):
        p = os.path.join(root, f"test2_cnn_fsky{f}.h5")
        if os.path.exists(p):
            with h5py.File(p) as h:
                yield f"t2_fsky{float(f):g}_noise0", 2, 0, h["maps"][:], h["ell_ep_bp"][:].astype(float)
    p = os.path.join(root, "test2_cnn_nside32_fsky0.1.h5")
    if os.path.exists(p):
        with h5py.File(p) as h:
            yield "t2_fsky0.1_noise0_nside32", 2, 0, h["maps"][:], h["ell_ep_bp"][:].astype(float)
    p = os.path.join(root, "test3_cnn.h5")
    if os.path.exists(p):
        with h5py.File(p) as h:
            yield "t3_fsky1_noise0", 3, 0, h["maps"][:], h["tau_spectrum_index"][:]


def check_archive_and_simulator(rep, root, n_sim=1000, n_slow=200):
    """Both kinds of maps with the same checks, ``n_slow`` maps at N_side = 32; returns the labels of each configuration."""
    import torch

    from train import Simulator
    labels, seen, harm = {}, {}, {}
    for name, test, noise, maps, lab in archive(root):
        nside = resolution(name)
        if (test > 1, nside) not in harm:
            harm[test > 1, nside] = Harmonics(test > 1, nside, nside == NSIDE)
        h, n = harm[test > 1, nside], len(maps) if nside == NSIDE else n_slow
        spectra, idx = None, lab
        if test == 3:
            tau, spectra = tau_spectra(root)
            idx = lab[:, 1].astype(int)
            rep.check("labels " + name, "tau equals the grid value", np.allclose(tau[idx], lab[:, 0], atol=1e-6))
            lab = lab[:, :1]
        labels[name] = lab
        check_labels(rep, name, lab, *((0.03, 0.08) if test == 3 else (5 * nside / 16, 20 * nside / 16)))
        key = maps[:, ..., :50].tobytes()
        if key not in seen:  # the noiseless maps of Test 2 may be the same at every sky fraction
            check_maps(rep, "archive " + name, h, maps[:n], expected(h, test, idx[:n], spectra), noise)
            seen[key] = name
        for s in {"t2_fsky1_noise0": (1, 5), "t3_fsky1_noise0": (0.2,)}.get(name, ()):
            check_maps(rep, f"archive t{test}_fsky1_noise{s}", h, add_test_noise(maps, s), expected(h, test, idx, spectra), s)
            labels[f"t{test}_fsky1_noise{s}"] = lab
        if name == "t2_fsky0.1_noise0":
            labels["t2_fsky0.1_noise1"] = labels["t2_fsky0.1_noise5"] = lab
        if test == 3:
            labels["t3_fsky0.5_noise0.2"] = lab
        # the simulator, at labels of its own
        for s in {1: (noise,), 2: (0, 1, 5) if name.startswith("t2_fsky1_") else (0,) if nside > 16 else (), 3: (0, 0.2)}[test]:
            sim = Simulator(test, s, 1.0, root, torch.device("cpu"), nside)
            par = sim.parameters(n_sim if nside == NSIDE else n_slow, 99)
            x = sim.maps(par, torch.Generator().manual_seed(99)).numpy()
            # the row of the grid in Test 3; the simulator works in single precision, including the peaks
            use = np.abs(tau[None] - par).argmin(1) if test == 3 else par.astype(np.float32).astype(float)
            check_maps(rep, f"simulator t{test}_noise{s}" + ("" if nside == NSIDE else f"_nside{nside}"), h, x, expected(h, test, use, spectra), s)
    return labels


# ------------------------------------------------------------------------------ estimators

def paired_z(x):
    """Mean of x over the maps in standard errors, one value per parameter."""
    return x.mean(0) / (x.std(0, ddof=1) / len(x) ** 0.5)


def check_exact(rep, exact, labels):
    """Calibration of each exact posterior, and ordering between them."""
    for c, z in exact.items():
        g, e, m = "exact " + c, z["truth"] - z["mean"], z["mean"]
        if c in labels:
            rep.check(g, "labels are the archived ones", np.allclose(z["truth"], labels[c], atol=1e-5))
        for k, s in enumerate(paired_z(e)):
            rep.sigma(g, f"mean error, parameter {k}", s)
        for k, s in enumerate(paired_z(e * (m - m.mean(0)))):
            rep.sigma(g, f"error correlated with the estimate, parameter {k}", s)
        for k, s in enumerate(paired_z(e**2 / z["sd"] ** 2 - 1)):
            rep.sigma(g, f"size of the errors, parameter {k}", s)
    # the data of the second configuration are a degraded version of those of the first
    chain = [f"t2_fsky{f}_noise0" for f in ("1", "0.5", "0.2", "0.1", "0.05")]
    pairs = [*zip(chain, chain[1:]), *((f"t2_fsky{f}_noise0", f"t2_fsky{f}_noise{n}") for f in ("1", "0.1") for n in (1, 5)),
             *(("t2_fsky1_noise%d" % n, "t2_fsky0.1_noise%d" % n) for n in (1, 5)), ("t3_fsky1_noise0", "t3_fsky0.5_noise0.2")]
    for a, b in pairs:
        if a in exact and b in exact and np.allclose(exact[a]["truth"], exact[b]["truth"]):
            check_bound(rep, f"exact {b}", exact[a], exact[b]["mean"])


def check_bound(rep, name, z, f):
    """No function f of the map can improve on the exact posterior mean."""
    e, d = z["truth"] - z["mean"], f - z["mean"]
    for k, s in enumerate(paired_z(e * d)):
        rep.sigma("bound", f"{name}, parameter {k}: correlated with the error of the optimum", s)
    gain = ((z["truth"] - f) ** 2 - e**2) / z["sd"] ** 2
    for k, s in enumerate(paired_z(gain)):
        rep.check("bound", f"{name}, parameter {k}: more accurate than the optimum", s > -LIMIT, f"{s:+.1f} sigma")


def check_full_sky_errors(rep, exact, n=6000):
    """The exact errors on the full sky, from chi-square numbers instead of maps.

    With white noise the coefficients at l > 30 are slightly noisier than assumed here, but
    they carry no information; a relative tolerance of 1% covers it.
    """
    rng, g = np.random.default_rng(3), np.linspace(5, 20, 1501)
    for test, noise in ((1, 0), (1, 5), (1, 10), (1, 15), (2, 0), (2, 1), (2, 5)):
        c = f"t{test}_fsky1_noise{noise}"
        if c not in exact:
            continue
        ell = np.arange(0 if test == 1 else 2, LMAX + 1)
        nu, nl = 2 * ell + 1, noise**2 * 4 * np.pi / (12 * NSIDE**2)
        p = rng.uniform(5, 20, n)
        s = rng.chisquare(nu, (n, len(ell))) * (peak(ell, p[:, None]) + nl)
        C = peak(ell, g[:, None]) + nl
        L = -0.5 * (s @ (1 / C).T + (np.log(C) @ nu)[None])
        P = np.exp(L - L.max(1, keepdims=True))
        est = (P @ g) / P.sum(1)
        a = 100 * np.abs(est / p - 1)
        b = (100 * np.abs(exact[c]["mean"] / exact[c]["truth"] - 1)).mean(1)
        err = np.hypot(a.std() / n**0.5, b.std() / len(b) ** 0.5)
        rep.sigma("exact full-sky Monte Carlo", c, (b.mean() - a.mean()) / np.hypot(err, 0.01 * a.mean()), 4)


# ------------------------------------------------------------------------------ runs

NAME = re.compile(r"t(\d)_([a-z0-9]+)_([a-z0-9]+)_fsky([\d.]+)_noise([\d.]+(?:_nside\d+)?)_seed(\d+)")


def expected_runs():
    """Names of the runs of run_list.py."""
    import run_list
    return set(run_list.names())


def one_cycle(epoch, epochs, lr, steps):
    """Learning rate at the start of an epoch: a cosine up from lr / 25 in 30% of the steps, and one down to 0."""
    total, step = epochs * steps, (epoch - 1) * steps
    top = 0.3 * total - 1
    if step <= top:
        return lr / 25 + (lr - lr / 25) * (1 - np.cos(np.pi * step / top)) / 2
    return lr / 25e4 + (lr - lr / 25e4) * (1 + np.cos(np.pi * (step - top) / (total - 1 - top))) / 2


def plateau(val, lr, patience):
    """Learning rate of each epoch: divided by 10 after more than ``patience`` epochs without an improvement of 1e-4."""
    out, best, wait = [], np.inf, 0
    for v in val:
        out.append(lr)
        best, wait = (v, 0) if v < best * (1 - 1e-4) else (best, wait + 1)
        if wait > patience:
            lr, wait = lr / 10 if 0.9 * lr > 1e-8 else lr, 0
    return out


def check_run(rep, name, z, run, labels, exact):
    """One network: protocol, bookkeeping, and the optimality bound."""
    m = NAME.fullmatch(name)
    cfg = f"t{m[1]}_fsky{m[4]}_noise{m[5]}"
    p, t = z["test_pred"].astype(float), z["test_true"].astype(float)
    rep.check("runs", f"{name}: predictions", p.shape == t.shape and np.isfinite(p).all())
    if cfg in labels:
        rep.check("runs", f"{name}: test labels", t.shape == labels[cfg].shape and np.allclose(t, labels[cfg], atol=1e-5))
    if cfg in exact:
        check_bound(rep, name, exact[cfg], p)
    rep.check("runs", f"{name}: has a history", run is not None)
    if run is None:
        return
    kt19 = m[3] == "kt19"
    settings = dict(KT19 if kt19 else RECIPE[m[2]])
    settings["epochs"] *= 2 if m[3] == "long" else 1
    want = dict(settings, n_train=N_TRAIN, n_val=N_VAL, test=int(m[1]), arch=m[2], protocol=m[3],
                f_sky=float(m[4]), noise=float(m[5].split("_")[0]), nside=resolution(name), seed=int(m[6]))
    run = {"nside": NSIDE, **run}  # the first runs do not name it
    for k, v in want.items():
        rep.check("runs", f"{name}: {k}", run[k] == v, f"is {run[k]}, not {v}")
    epoch, _, val, lr = map(list, zip(*run["history"]))
    rep.check("runs", f"{name}: epochs in order", epoch == list(range(1, len(val) + 1)))
    end = settings["epochs"]
    if kt19:  # first epoch with 20 epochs since the best one
        end = next((i for i in range(1, end) if i - 1 - int(np.argmin(val[:i])) >= settings["stop"]), end)
        rates = plateau(val, settings["lr"], settings["patience"])
    else:
        steps = -(-N_TRAIN // settings["batch"])
        rates = [one_cycle(q, end, settings["lr"], steps) for q in epoch]
    rep.check("runs", f"{name}: last epoch", len(val) == end, f"{len(val)}, not {end}")
    rep.check("runs", f"{name}: learning rates", np.allclose(lr, rates, rtol=1e-6, atol=1e-15))
    rep.check("runs", f"{name}: number of maps", run["maps_seen"] == N_TRAIN * (len(val) if m[3] in ("fresh", "long") else 1))
    rep.check("runs", f"{name}: simulated maps like the archived ones", run["archive_deviation"] < 6, f"{run['archive_deviation']:.1f} sigma")
    e = lambda k: 100 * np.abs(z[k + "_pred"].astype(float) / z[k + "_true"] - 1)
    rep.check("runs", f"{name}: stored test error", np.allclose(e("test").mean(0), run["test_error"], rtol=1e-4))
    rep.check("runs", f"{name}: validation error of the best epoch", np.isclose(run["val_error"], min(val), rtol=1e-6))
    lo, hi = 5.0 * want["nside"] / 16, 20.0 * want["nside"] / 16
    lab = np.random.default_rng(1234).uniform(lo, hi, size=(N_VAL, int(m[1]) if m[1] != "3" else 1))
    if m[1] != "3":
        train = np.random.default_rng(int(m[6])).uniform(lo, hi, size=(N_TRAIN, int(m[1])))
        for k, other in (("validation", lab), ("test", t)):
            both = np.intersect1d(train[:, 0].astype(np.float32), other[:, 0].astype(np.float32))
            rep.check("runs", f"{name}: {k} maps in the training set", len(both) < 0.1 * len(other), f"{len(both)} labels")
    if "val_pred" in z:  # only in the archive, not in the repository
        rep.check("runs", f"{name}: network of the best epoch", np.isclose(e("val").mean(), min(val), rtol=1e-3))
        if m[1] != "3":
            rep.check("runs", f"{name}: validation labels", np.allclose(z["val_true"], lab, atol=1e-5))
        a, b = e("val").mean(1), e("test").mean(1)
        rep.sigma("validation against test", name, (b.mean() - a.mean()) / np.hypot(a.std() / len(a) ** 0.5, b.std() / len(b) ** 0.5), 4.5)
    if m[3] in ("fresh", "long"):  # with fresh maps there is no overfitting: the end is as good as the best epoch
        end = min(val[-3:])  # one epoch alone can fluctuate by a few per cent
        rep.check("converged", name, end < 1.03 * min(val), f"{end:.3f}% at the end, {min(val):.3f}% at best")


def check_group(rep, cfg, preds):
    """The seeds of one configuration: distinct networks with similar errors."""
    names = sorted(preds)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rep.check("seeds", f"{a} and {b} are the same network", not np.allclose(preds[a], preds[b], rtol=1e-6))


def check_summary(rep, S, nets, exact):
    """summary.json against errors recomputed here."""
    groups = {}
    for name, (p, t) in nets.items():
        m = NAME.fullmatch(name)
        groups.setdefault((f"t{m[1]}_fsky{m[4]}_noise{m[5]}", f"{m[2]}_{m[3]}"), {})[m[6]] = (
            float(np.mean([100 * abs(q - r) / r for q, r in zip(p.ravel().tolist(), t.ravel().tolist())])))
    have = {(c, a) for c, v in S["net"].items() for a in v}
    rep.check("summary", "same configurations", have == set(groups), str(have ^ set(groups)))
    for (c, a), by_seed in groups.items():
        d, e = S["net"].get(c, {}).get(a), list(by_seed.values())
        if d:
            rep.check("summary", f"{c} {a} errors by seed", d["by_seed"].keys() == by_seed.keys()
                      and all(np.isclose(d["by_seed"][s], by_seed[s], rtol=1e-6) for s in by_seed))
            rep.check("summary", f"{c} {a}", np.isclose(d["err"], np.mean(e), rtol=1e-6) and d["n_seeds"] == len(e))
            rep.check("summary", f"{c} {a} seeds", len(e) < 2 or np.isclose(d["seed"], np.std(e, ddof=1), rtol=1e-5))
    for c, z in exact.items():
        err = float((100 * np.abs(z["mean"] / z["truth"] - 1)).mean())
        rep.check("summary", f"{c} exact", c in S["exact"] and np.isclose(S["exact"][c]["err"], err, rtol=1e-6))


def check_origin(rep, results, nets, exact, complete=False):
    """The analyses of the errors on the noiseless full-sky maps of Test 2."""
    cfg, errors = "t2_fsky1_noise0", {}
    for name, (p, t) in nets.items():
        m = NAME.fullmatch(name)
        if name.startswith("t2_") and name.endswith(f"_fsky1_noise0_seed{m[6]}"):
            errors.setdefault(f"{m[2]}_{m[3]}", []).append(float(np.mean(100 * np.abs(p / t - 1))))
    found = {}
    for file in ("error_origin.json", "rotations.json"):
        path = os.path.join(results, file)
        if os.path.exists(path):
            with open(path) as h:
                found[file] = json.load(h)
        elif complete:
            rep.check("complete", f"missing {file}", False)
    if "error_origin.json" in found:
        d = found["error_origin.json"]
        if cfg in exact:
            e = float((100 * np.abs(exact[cfg]["mean"] / exact[cfg]["truth"] - 1)).mean())
            rep.check("origin", "error_origin.json exact error", abs(d["exact_error"] / e - 1) < 0.02, d["exact_error"])
        rep.check("origin", "error_origin.json seeds", {a: q["n_seeds"] for a, q in d["network"].items()} == {a: len(e) for a, e in errors.items()})
    if "rotations.json" in found:
        d = found["rotations.json"]
        rep.check("origin", "rotations.json seeds", {a: q["n_seeds"] for a, q in d.items()} == {a: len(e) for a, e in errors.items()})
        for a, q in d.items():
            # the statistical error of the mean over 1000 maps is 3%, and rotated maps share their skies
            rep.check("origin", f"rotations.json {a}", a in errors and abs(q["error"] / np.mean(errors[a]) - 1) < 0.1, q["error"])
            rep.check("origin", f"rotations.json {a} share", 0 <= q["share"] <= 1 and q["averaged"] <= 1.01 * q["error"])


def load_exact(root):
    """Finest exact posterior of each configuration."""
    out = {}
    for f in glob.glob(os.path.join(root, "exact", "*_reg0.0001.npz")):
        m = re.search(r"exact_(t\d_fsky[\d.]+_noise[\d.]+(?:_nside\d+)?)_K(\d+)_", f)
        if m[1] not in out or int(m[2]) > out[m[1]][0]:
            out[m[1]] = (int(m[2]), {k: v for k, v in np.load(f).items()})
    return {k: v for k, (_, v) in sorted(out.items())}


def validate(test_sets, results, complete=False, maps=True):
    """All the checks; returns the Report."""
    rep = Report()
    if maps:
        labels = check_archive_and_simulator(rep, test_sets)
    else:
        labels = {n: lab[:, :1] if t == 3 else lab for n, t, _, _, lab in archive(test_sets)}
    exact = load_exact(results)
    check_exact(rep, exact, labels)
    check_full_sky_errors(rep, exact)
    nets, groups = {}, {}
    for f in sorted(glob.glob(os.path.join(results, "networks", "*_pred.npz"))):
        name = os.path.basename(f)[:-9]
        z, j = np.load(f), os.path.join(results, "networks", name + ".json")
        run = None
        if os.path.exists(j):
            with open(j) as h:
                run = json.load(h)
        z = {k: z[k] for k in z.files}
        check_run(rep, name, z, run, labels, exact)
        nets[name] = z["test_pred"].astype(float), z["test_true"].astype(float)
        groups.setdefault(re.sub("_(fresh|long|stored|kt19)_", "_", name).rsplit("_", 1)[0], {})[name] = nets[name][0]
    for c, p in groups.items():
        check_group(rep, c, p)
    # pseudo-spectrum fits are functions of the map too
    for f in glob.glob(os.path.join(results, "nmt", "nmt_*.npz")):
        m, z = re.search(r"fsky([\d.]+)(?:_noise([\d.]+))?_K", f), np.load(f)
        c = f"t2_fsky{m[1]}_noise{m[2] or 0}"
        for k in z.files:
            if c in exact and z[k].shape == exact[c]["truth"].shape and k != "truth":
                check_bound(rep, f"{os.path.basename(f)[:-4]} {k}", exact[c], z[k])
    p = os.path.join(results, "input_information.json")
    if os.path.exists(p):
        with open(p) as h:
            for k, v in json.load(h)["pull_std"].items():
                rep.check("fits", f"input_information {k}: grid too coarse, posteriors too narrow", max(v) < 1.5, str(v))
    p = os.path.join(results, "summary.json")
    if os.path.exists(p):
        with open(p) as h:
            check_summary(rep, json.load(h), nets, exact)
    check_origin(rep, results, nets, exact, complete)
    missing = expected_runs() - set(nets)
    print(f"{len(nets)} networks, {len(missing)} still missing; {len(exact)} exact posteriors")
    rep.check("runs", "unexpected files", not set(nets) - expected_runs(), str(sorted(set(nets) - expected_runs())))
    if complete:
        rep.check("complete", "missing networks", not missing, str(sorted(missing)))
        want = {re.sub(r"_[a-z0-9]+_(fresh|long|stored|kt19)_", "_", n).rsplit("_", 1)[0] for n in expected_runs()}
        rep.check("complete", "missing exact posteriors", want <= set(exact), str(sorted(want - set(exact))))
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_sets", required=True, help="directory of the archived test sets (Zenodo 25252749)")
    p.add_argument("--results", default="paper/results")
    p.add_argument("--complete", action="store_true", help="fail if a configuration of the campaign is missing")
    p.add_argument("--skip_maps", action="store_true", help="only check the results, not the maps (faster)")
    a = p.parse_args()
    rep = validate(a.test_sets, a.results, a.complete, not a.skip_maps)
    rep.show()
    sys.exit(bool(rep.failed))


if __name__ == "__main__":
    main()
