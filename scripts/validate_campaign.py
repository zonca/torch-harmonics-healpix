#!/usr/bin/env python3
"""Validate the archived maps, the simulator, and every stored result of results_v5.

The unit tests check the code on toy data.  This script checks the real files, with
statements that hold whatever the code does:

maps     Divided by the square root of their theoretical spectrum, the harmonic
         coefficients of a map are independent standard normal numbers.  This is
         tested multipole by multipole for the archived maps and for the maps that
         ``train_controls.Simulator`` draws, with the same function, so a wrong
         spectrum, amplitude, band limit, noise level, or label shows up.
labels   Uniform, uncorrelated, not repeated, identical in all the files that use them.
exact    A posterior mean m has errors that average to zero given m, with the size
         that the posterior claims; more sky and less noise can only help; on the full
         sky the error agrees with a Monte Carlo that never builds a map.
runs     Settings, stopping epoch, number of maps, and stored errors follow the
         protocol of the paper; no two runs share their predictions.
bound    The error of the exact posterior mean is uncorrelated with every function
         of the map: E[(theta - m)(f - m)] = 0.  A network that violates this has seen
         something that it should not have, or the reference is wrong.
summary  Errors recomputed here from the predictions equal summary.json.

Prints one line per group and every failure; exits with 1 if anything fails.
With --complete a missing configuration is a failure too.

Usage: python scripts/validate_campaign.py --test_sets DIR [--results results_v5] [--complete]
"""

import argparse
import functools
import glob
import importlib.util
import json
import os
import re
import sys

import h5py
import numpy as np

from torch_harmonics_healpix.data_generation_test2 import add_test_noise
from torch_harmonics_healpix.harmonic_basis import scalar_basis, spin2_basis

scalar_basis, spin2_basis = functools.lru_cache(scalar_basis), functools.lru_cache(spin2_basis)  # slow to build
NSIDE, LMAX, SIGMA_P = 16, 47, 5.0
PROTOCOL = dict(n_train=100000, n_val=10000, batch=32, max_epochs=150)
STOP = 20  # epochs without improvement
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

def peak(ell, p):
    """Spectrum of Tests 1 and 2, written independently of the other scripts."""
    return np.exp(-0.5 * ((ell - p) / SIGMA_P) ** 2) + 1e-5


class Harmonics:
    """Least-squares harmonic coefficients of full-sky maps, and their noise variance."""

    def __init__(self, pol):
        if pol:
            ell, YE, YB = spin2_basis(NSIDE, LMAX)
            self.ell, self.field, self.Y = np.tile(ell, 2), np.repeat([0, 1], len(ell)), np.hstack([YE, YB])
        else:
            self.ell, self.Y = scalar_basis(NSIDE, LMAX)
            self.field = np.zeros(len(self.ell), int)
        N = np.linalg.inv(self.Y.T @ self.Y)
        self.noise, self.analysis = np.diag(N), N @ self.Y.T

    def __call__(self, maps):
        """Coefficients [mode, map] and rms of what is left of each map outside the band limit."""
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
        rep.check(g, "power beyond the band limit", rest.max() < 1e-5 * np.abs(maps).max(), f"{rest.max():.1e}")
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
    return peak(harm.ell[:, None], lab[:, harm.field].T)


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
    p = os.path.join(root, "test3_cnn.h5")
    if os.path.exists(p):
        with h5py.File(p) as h:
            yield "t3_fsky1_noise0", 3, 0, h["maps"][:], h["tau_spectrum_index"][:]


def check_archive_and_simulator(rep, root, n_sim=1000):
    """Both kinds of maps with the same checks; returns the labels of each configuration."""
    import torch
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_controls.py")
    spec = importlib.util.spec_from_file_location("train_controls", path)
    controls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controls)
    controls.scalar_basis, controls.spin2_basis = scalar_basis, spin2_basis
    labels, seen, harm = {}, {}, {}
    for name, test, noise, maps, lab in archive(root):
        h = harm.setdefault(test > 1, None) or Harmonics(test > 1)
        harm[test > 1] = h
        spectra, idx = None, lab
        if test == 3:
            tau, spectra = tau_spectra(root)
            idx = lab[:, 1].astype(int)
            rep.check("labels " + name, "tau equals the grid value", np.allclose(tau[idx], lab[:, 0], atol=1e-6))
            lab = lab[:, :1]
        labels[name] = lab
        check_labels(rep, name, lab, *((0.03, 0.08) if test == 3 else (5, 20)))
        key = maps[:, ..., :50].tobytes()
        if key not in seen:  # the noiseless maps of Test 2 may be the same at every sky fraction
            check_maps(rep, "archive " + name, h, maps, expected(h, test, idx, spectra), noise)
            seen[key] = name
        for s in ((1, 5) if name == "t2_fsky1_noise0" else ()):
            check_maps(rep, f"archive t2_fsky1_noise{s}", h, add_test_noise(maps, s), expected(h, 2, idx), s)
            labels[f"t2_fsky1_noise{s}"] = lab
        if name == "t2_fsky0.1_noise0":
            labels["t2_fsky0.1_noise1"] = labels["t2_fsky0.1_noise5"] = lab
        # the simulator, at labels of its own
        for s in {1: (noise,), 2: (0, 1, 5) if name.startswith("t2_fsky1_") else (), 3: (0,)}[test]:
            sim = controls.Simulator(test, s, 1.0, os.path.join(root, "test3_tau_grid.fits"), torch.device("cpu"))
            i, l = sim.labels(n_sim, np.random.default_rng(99))
            x = sim.maps(torch.from_numpy(l.astype(np.float32)), i, torch.Generator().manual_seed(99)).numpy()
            # the simulator works in single precision, including its labels
            use = i if test == 3 else l.astype(np.float32).astype(float)
            check_maps(rep, f"simulator t{test}_noise{s}", h, x, expected(h, test, use, spectra), s)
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
             *(("t2_fsky1_noise%d" % n, "t2_fsky0.1_noise%d" % n) for n in (1, 5))]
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

NAME = re.compile(r"t(\d)_([a-z0-9]+)_([a-z0-9]+)_fsky([\d.]+)_noise([\d.]+)_seed(\d+)")


def expected_runs():
    """Names of the runs of scripts/config_list.py, and of the released networks."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_list.py")
    spec = importlib.util.spec_from_file_location("config_list", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    out = set()
    for part in (cfg.gpu(), cfg.cpu(), cfg.mlp()):
        for line in (q for block in part for q in block):
            a = dict(zip(*[iter(line.replace("--", "").split())] * 2))
            out.add(f"t{a['test']}_{a['arch']}_{a['regime']}_fsky{float(a['f_sky']):g}_noise{a['noise']}_seed{a['seed']}")
    for c in [f"t1_spectral_v4b_fsky1_noise{n}" for n in (0, 5, 10, 15)] + ["t3_spectral_v4b_fsky1_noise0"] + \
             [f"t2_spectral_v4b_fsky{f}_noise0" for f in ("1", "0.5", "0.2", "0.1", "0.05")]:
        out |= {f"{c}_seed{s}" for s in (42, 123, 777)}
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
    if m[3] == "v4b":
        return
    rep.check("runs", f"{name}: has a history", run is not None)
    if run is None:
        return
    want = dict(PROTOCOL, test=int(m[1]), arch=m[2], regime=m[3], f_sky=float(m[4]), noise=float(m[5]), seed=int(m[6]))
    for k, v in want.items():
        rep.check("runs", f"{name}: {k}", run[k] == v, f"is {run[k]}, not {v}")
    val, best, bad, stop = [q[2] for q in run["history"]], np.inf, 0, None
    for i, v in enumerate(val):
        best, bad = (v, 0) if v < best else (best, bad + 1)
        if bad == STOP and stop is None:
            stop = i + 1
    rep.check("runs", f"{name}: epochs in order", [q[0] for q in run["history"]] == list(range(1, len(val) + 1)))
    rep.check("runs", f"{name}: stopping epoch", len(val) == (stop or PROTOCOL["max_epochs"]), f"{len(val)}, not {stop}")
    # learning rate of each epoch, stored since 23 December 2026: divided by 10 after more
    # than 5 epochs without an improvement of at least 1e-4 of the validation error
    lr, ref, wait = 1e-3, np.inf, 0
    for i, q in enumerate(run["history"]):
        if len(q) > 3:
            rep.check("runs", f"{name}: learning rate of epoch {i + 1}", np.isclose(q[3], lr, rtol=1e-6, atol=0), f"{q[3]}, not {lr}")
        ref, wait = (q[2], 0) if q[2] < ref * (1 - 1e-4) else (ref, wait + 1)
        if wait > 5:
            lr, wait = lr / 10 if 0.9 * lr > 1e-8 else lr, 0
    n = PROTOCOL["n_train"] * (len(val) if m[3] == "fresh" else 1)
    rep.check("runs", f"{name}: number of maps", run["distinct_maps"] == n)
    e = lambda k: 100 * np.abs(z[k + "_pred"].astype(float) / z[k + "_true"] - 1)
    rep.check("runs", f"{name}: stored test error", np.allclose(e("test").mean(0), run["test_pct"], rtol=1e-4))
    rep.check("runs", f"{name}: network of the best epoch",
              np.isclose(e("val").mean(), min(val), rtol=1e-3) and np.isclose(run["best_val_pct"], min(val), rtol=1e-6))
    if m[1] != "3":
        lab = np.random.default_rng(1234).uniform(5.0, 20.0, size=(PROTOCOL["n_val"], int(m[1])))
        rep.check("runs", f"{name}: validation labels", np.allclose(z["val_true"], lab, atol=1e-5))
        train = np.random.default_rng(int(m[6])).uniform(5.0, 20.0, size=(PROTOCOL["n_train"], int(m[1])))
        for k, other in (("validation", z["val_true"]), ("test", t)):
            both = np.intersect1d(train[:, 0].astype(np.float32), other[:, 0].astype(np.float32))
            rep.check("runs", f"{name}: {k} maps in the training set", len(both) < 0.1 * len(other), f"{len(both)} labels")
    a, b = e("val").mean(1), e("test").mean(1)
    rep.sigma("validation against test", name, (b.mean() - a.mean()) / np.hypot(a.std() / len(a) ** 0.5, b.std() / len(b) ** 0.5), 4.5)
    # the last epochs of a finished training no longer improve
    rep.check("converged", name, stop is not None or min(val[:-10]) < 1.01 * min(val), "still improving at the last epoch")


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
        groups.setdefault((f"t{m[1]}_fsky{m[4]}_noise{m[5]}", f"{m[2]}_{m[3]}"), []).append(
            float(np.mean([100 * abs(q - r) / r for q, r in zip(p.ravel().tolist(), t.ravel().tolist())])))
    have = {(c, a) for c, v in S["net"].items() for a in v}
    rep.check("summary", "same configurations", have == set(groups), str(have ^ set(groups)))
    for (c, a), e in groups.items():
        d = S["net"].get(c, {}).get(a)
        if d:
            rep.check("summary", f"{c} {a}", np.isclose(d["err"], np.mean(e), rtol=1e-6) and d["n_seeds"] == len(e))
            rep.check("summary", f"{c} {a} seeds", len(e) < 2 or np.isclose(d["seed"], np.std(e, ddof=1), rtol=1e-5))
    for c, z in exact.items():
        err = float((100 * np.abs(z["mean"] / z["truth"] - 1)).mean())
        rep.check("summary", f"{c} exact", c in S["exact"] and np.isclose(S["exact"][c]["err"], err, rtol=1e-6))


def load_exact(root):
    """Finest exact posterior of each configuration."""
    out = {}
    for f in glob.glob(os.path.join(root, "exact", "*_reg0.0001.npz")):
        m = re.search(r"exact_(t\d_fsky[\d.]+_noise[\d.]+)_K(\d+)_", f)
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
    for f in sorted(glob.glob(os.path.join(results, "pred", "*_pred.npz"))):
        name = os.path.basename(f)[:-9]
        z, j = np.load(f), os.path.join(results, "runs", name + ".json")
        run = None
        if os.path.exists(j):
            with open(j) as h:
                run = json.load(h)
        z = {k: z[k] for k in z.files}
        check_run(rep, name, z, run, labels, exact)
        nets[name] = z["test_pred"].astype(float), z["test_true"].astype(float)
        groups.setdefault(name.rsplit("_", 1)[0].replace("_fixed", "").replace("_fresh", "").replace("_v4b", ""), {})[name] = nets[name][0]
    for c, p in groups.items():
        check_group(rep, c, p)
    # pseudo-spectrum fits are functions of the map too
    for f in glob.glob(os.path.join(results, "nmt", "nmt_*.npz")):
        m, z = re.search(r"fsky([\d.]+)(?:_noise([\d.]+))?_K", f), np.load(f)
        c = f"t2_fsky{m[1]}_noise{m[2] or 0}"
        for k in z.files:
            if c in exact and z[k].shape == exact[c]["truth"].shape and k != "truth":
                check_bound(rep, f"{os.path.basename(f)[:-4]} {k}", exact[c], z[k])
    p = os.path.join(results, "summary.json")
    if os.path.exists(p):
        with open(p) as h:
            check_summary(rep, json.load(h), nets, exact)
    missing = expected_runs() - set(nets)
    print(f"{len(nets)} networks, {len(missing)} still missing; {len(exact)} exact posteriors")
    rep.check("runs", "unexpected files", not set(nets) - expected_runs(), str(sorted(set(nets) - expected_runs())))
    if complete:
        rep.check("complete", "missing networks", not missing, str(sorted(missing)))
        want = {re.sub(r"_[a-z0-9]+_(fixed|fresh|v4b)_", "_", n).rsplit("_", 1)[0] for n in expected_runs()}
        rep.check("complete", "missing exact posteriors", want <= set(exact), str(sorted(want - set(exact))))
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_sets", required=True, help="directory of the archived test sets (Zenodo 25252749)")
    p.add_argument("--results", default="results_v5")
    p.add_argument("--complete", action="store_true", help="fail if a configuration of the campaign is missing")
    p.add_argument("--skip_maps", action="store_true", help="only check the results, not the maps (faster)")
    a = p.parse_args()
    rep = validate(a.test_sets, a.results, a.complete, not a.skip_maps)
    rep.show()
    sys.exit(bool(rep.failed))


if __name__ == "__main__":
    main()
