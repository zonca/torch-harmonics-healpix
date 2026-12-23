#!/usr/bin/env python3
"""Why the NaMaster peak fit fails at N_side = 16, and what a calibrated fit achieves.

Data vector: the purified, deconvolved, binned NaMaster EE and BB bandpowers of
the v4b baseline (C1 5 deg apodization, purify_b, delta l = 2, l = 4..31).
They are quadratic in the map, so for the Gaussian benchmark skies their mean
and covariance are computed exactly for every (l_E, l_B) by propagating the
signal covariance through the NaMaster operators (no Monte Carlo):

    alm = A d ,  M(theta) = A S(theta) A^T ,
    <C_l^XY> = tr M_ll^XY / (2l+1),  Cov = 2 sum |M|^2 / ((2l+1)(2l'+1)) .

Three fits of the same bandpowers, all with the prior 5 < l_p < 20:
  v4b         band-averaged theory, Var = 2 C_b^2 / (f_sky N_modes), E and B independent
  +lnVar      the same with the missing normalization ln Var
  calibrated  exact mean and full covariance, Gaussian likelihood, posterior mean
With --coupled the calibrated fit uses the binned pseudo-spectra BEFORE
deconvolution.  Deconvolution is formally invertible but nearly singular on
small patches at N_side = 16; forward-modelling the coupled spectra avoids it.
Runs on the archived CNN test maps. Needs pymaster.
"""

import argparse
import json
import os

import h5py
import healpy as hp
import numpy as np
import pymaster as nmt
from scipy.optimize import minimize_scalar

from torch_harmonics_healpix.harmonic_basis import spin2_basis

NSIDE, LMAX, SIGMA_P, NLB = 16, 47, 5.0, 2
peak = lambda ell, p: np.exp(-(ell - p) ** 2 / (2 * SIGMA_P**2)) + 1e-5


def real_alm(alm):
    """Complex alm -> real modes with the ordering of spin2_basis."""
    out = np.empty((LMAX + 1) ** 2)
    k = 0
    for q in range(LMAX + 1):
        i = hp.Alm.getidx(LMAX, q, np.arange(q + 1))
        a = alm[i]
        out[k] = a[0].real
        out[k + 1:k + 2 * q + 1:2] = a[1:].real * 2**0.5
        out[k + 2:k + 2 * q + 2:2] = a[1:].imag * 2**0.5
        k += 2 * q + 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--f_sky", type=float, required=True)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--apo", type=float, default=5.0)
    p.add_argument("--no_purify", action="store_true")
    p.add_argument("--coupled", action="store_true")
    p.add_argument("--ratios_only", action="store_true",
                   help="only compare exact and assumed bandpower moments, at three peak positions")
    p.add_argument("--test_sets", required=True)
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    with h5py.File(f"{a.test_sets}/test2_cnn_fsky{a.f_sky}.h5") as h:
        d, truth, mask = h["maps"][:], h["ell_ep_bp"][:].astype(float), h["mask"][:].astype(float)
    npix = mask.size
    apo = nmt.mask_apodization(mask, aposize=a.apo, apotype="C1")
    pur = not a.no_purify
    bins = nmt.NmtBin.from_nside_linear(NSIDE, NLB)
    f0 = nmt.NmtField(apo, np.zeros((2, npix)), purify_b=pur)
    w = nmt.NmtWorkspace()
    w.compute_coupling_matrix(f0, f0, bins)

    # NaMaster map -> alm operator, one observed pixel at a time
    obs = np.where(np.r_[apo, apo] > 0)[0]
    A = np.empty((2, (LMAX + 1) ** 2, len(obs)))
    for j, o in enumerate(obs):
        e = np.zeros(2 * npix)
        e[o] = 1.0
        al = nmt.NmtField(apo, e.reshape(2, npix), purify_b=pur).get_alms()
        for x in (0, 1):
            A[x, :, j] = real_alm(al[x])
    A = A.reshape(-1, len(obs))
    lrow = np.tile(np.concatenate([np.full(2 * q + 1, q) for q in range(LMAX + 1)]), 2)
    comp = np.repeat([0, 1], (LMAX + 1) ** 2)

    # bandpowers = D . pseudo-C_l(EE, EB, BE, BB); D by unit vectors
    nl = LMAX + 1
    D = np.empty((4, bins.get_n_bands(), 4, nl))
    for c in range(4):
        for q in range(nl):
            u = np.zeros((4, nl))
            u[c, q] = 1
            D[:, :, c, q] = w.decouple_cell(u)
    keep = np.arange(1, 15)  # l = 4..31, as in v4b
    D = np.concatenate([D[0][keep], D[3][keep]]).reshape(2 * len(keep), 4 * nl)

    alm = A @ d.reshape(len(d), -1).T[obs]
    R = np.array([(lrow == q) & (comp == x) for x in (0, 1) for q in range(nl)], float)
    n = np.tile(2 * np.arange(nl) + 1.0, 2)
    ee, bb = (R[:nl] @ alm**2) / n[:nl, None], (R[nl:] @ alm**2) / n[:nl, None]
    half = (nl) ** 2
    eb = (R[:nl, :half] @ (alm[:half] * alm[half:])) / n[:nl, None]
    # C^EB = C^BE for an auto-spectrum: fold them, three spectra remain
    D = D.reshape(-1, 4, nl)
    D = np.concatenate([D[:, 0], D[:, 1] + D[:, 2], D[:, 3]], axis=1)
    data = D @ np.concatenate([ee, eb, bb])
    # cross-check against NaMaster itself
    f1 = nmt.NmtField(apo, d[0] * mask, purify_b=pur)
    ref = w.decouple_cell(nmt.compute_coupled_cell(f1, f1))
    ref = np.r_[ref[0][keep], ref[3][keep]]
    print("max relative mismatch with pymaster: %.1e" % (np.abs(data[:, 0] - ref) / np.abs(ref)).max())

    v4b_data = data
    if a.coupled:
        edges = np.arange(2, 38, NLB)
        Bn = np.array([(np.arange(nl) >= q) & (np.arange(nl) < q + NLB) for q in edges]) / NLB
        zero = np.zeros_like(Bn)
        D = np.block([[Bn, zero, zero], [zero, zero, Bn]])
        data = D @ np.concatenate([ee, eb, bb])

    if a.coupled:  # only l < 38 enters the data vector: drop the other alm rows
        cut = 38
        rows = lrow < cut
        A, D = A[rows], D.reshape(-1, 3, nl)[:, :, :cut].reshape(-1, 3 * cut)
        nl, half, n = cut, cut**2, np.tile(2 * np.arange(cut) + 1.0, 2)

    # exact moments on the parameter grid
    ell, YE, YB = spin2_basis(NSIDE, LMAX)
    KE, KB = A @ YE[obs], A @ YB[obs]
    x = np.cos(np.pi * (np.arange(a.K) + 0.5) / a.K)
    nod = 12.5 + 7.5 * x
    if not a.ratios_only:
        ME = [(KE * peak(ell, q)) @ KE.T for q in nod]
        MB = [(KB * peak(ell, q)) @ KB.T for q in nod]
    E, B = slice(0, half), slice(half, 2 * half)
    pair = [(E, E), (E, B), (B, B)]
    start = np.arange(nl) ** 2  # first real mode of each l
    nn = np.outer(n[:nl], n[:nl])
    lsum = lambda X: np.add.reduceat(np.add.reduceat(X, start, axis=0), start, axis=1) / nn

    def moments(M):
        """Exact mean and covariance of the bandpowers for alm covariance M."""
        mu = np.concatenate([np.add.reduceat(np.diagonal(M[i, j]), start) / n[:nl] for i, j in pair])
        blk = [[None] * 3 for _ in range(3)]
        for r, (i, j) in enumerate(pair):
            for c in range(r, 3):
                k, m = pair[c]
                blk[r][c] = lsum(M[i, k] * M[j, m] + M[i, m] * M[j, k])
                blk[c][r] = blk[r][c].T
        return D @ mu, D @ np.block(blk) @ D.T

    if a.ratios_only:
        be = np.array([[2 + NLB * b, 3 + NLB * b] for b in keep], float)
        nm = (2 * be + 1).sum(1) * np.mean(apo**2)
        res = dict(f_sky=a.f_sky, purify=pur, band_ell=be.mean(1).tolist(), peaks={})
        for q in (6.0, 12.5, 19.0):
            mu, C = moments((KE * peak(ell, q)) @ KE.T + (KB * peak(ell, q)) @ KB.T)
            t = peak(be, q).mean(1)
            res["peaks"][str(q)] = dict(rms_ratio=(np.sqrt(np.diag(C)) / np.tile(t * np.sqrt(2 / nm), 2)).tolist(),
                                        mean_ratio=(mu / np.tile(t, 2)).tolist())
        os.makedirs(a.outdir, exist_ok=True)
        with open(f"{a.outdir}/ratios_fsky{a.f_sky:g}{'' if pur else '_nopurify'}.json", "w") as f:
            json.dump(res, f, indent=1)
        print("ratios", a.f_sky, {k: [f"{x:.1f}" for x in v["rms_ratio"][:len(keep)]] for k, v in res["peaks"].items()})
        return

    lnl = np.empty((a.K, a.K, data.shape[1]))
    for i in range(a.K):
        for j in range(a.K):
            mu, C = moments(ME[i] + MB[j])
            c = np.linalg.cholesky(C)
            r = np.linalg.solve(c, data - mu[:, None])
            lnl[i, j] = -0.5 * (r**2).sum(0) - np.log(np.diag(c)).sum()
    V = np.polynomial.chebyshev.chebvander
    g = np.linspace(5, 20, 301)
    T = V((g - 12.5) / 7.5, a.K - 1) @ np.linalg.inv(V(x, a.K - 1))
    cal, sd = np.empty_like(truth), np.empty_like(truth)
    for k in range(len(truth)):
        G = T @ lnl[:, :, k] @ T.T
        P = np.exp(np.maximum(G - G.max(), -100))
        for ax in (0, 1):
            q = P.sum(1 - ax)
            q /= q.sum()
            cal[k, ax] = q @ g
            sd[k, ax] = np.sqrt(q @ (g - cal[k, ax]) ** 2)

    # v4b fit and its log-determinant correction
    be = [np.array([2 + NLB * b, 3 + NLB * b]) for b in keep]
    nm = np.array([np.sum(2 * q + 1) for q in be]) * np.mean(apo**2)
    bmat = np.array(be, float)
    th = lambda q: peak(bmat, q).mean(1)
    nb = len(keep)
    fits = {}
    for name, ln in (("v4b", 0.0), ("+lnVar", 1.0)):
        est = np.empty_like(truth)
        for k in range(len(truth)):
            for ax in (0, 1):
                o = v4b_data[ax * nb:(ax + 1) * nb, k]
                fun = lambda q: np.sum((o - th(q)) ** 2 / (2 * th(q) ** 2 / nm)) + ln * np.sum(np.log(th(q) ** 2))
                est[k, ax] = minimize_scalar(fun, bounds=(5, 20), method="bounded").x
        fits[name] = est
    fits["calibrated"] = cal

    # assumed vs exact bandpower rms at l_E = l_B = 12.5
    S = (KE * peak(ell, 12.5)) @ KE.T + (KB * peak(ell, 12.5)) @ KB.T
    mu, C = moments(S)
    if a.coupled:
        ratio = bias = np.zeros(2 * nb)
    else:
        ratio = np.sqrt(np.diag(C)) / np.tile(th(12.5) * np.sqrt(2 / nm), 2)
        bias = mu / np.tile(th(12.5), 2) - 1
    pct = {k: 100 * np.abs(v - truth) / truth for k, v in fits.items()}
    tag = f"nmt_fsky{a.f_sky:g}_K{a.K}_apo{a.apo:g}" + ("" if pur else "_nopurify") + ("_coupled" if a.coupled else "")
    res = dict(vars(a), band_ell=[float(b.mean()) for b in be], rms_ratio=ratio.tolist(), mean_bias=bias.tolist(),
               **{f"pct_{k}": v.mean(0).tolist() for k, v in pct.items()},
               **{f"median_{k}": np.median(v, 0).tolist() for k, v in pct.items()},
               pull_std=((cal - truth) / sd).std(0).tolist())
    os.makedirs(a.outdir, exist_ok=True)
    np.savez_compressed(f"{a.outdir}/{tag}.npz", truth=truth, sd=sd, **{k.strip("+"): v for k, v in fits.items()})
    with open(f"{a.outdir}/{tag}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(tag, {k: np.round(v.mean(0), 2).tolist() for k, v in pct.items()}, "pull std", np.round(res["pull_std"], 2))
    print("  E rms exact/assumed per band", np.array2string(ratio[:nb], precision=1, suppress_small=True, max_line_width=200))
    print("  B rms exact/assumed per band", np.array2string(ratio[nb:], precision=1, suppress_small=True, max_line_width=200))
    print("  mean bias E", np.array2string(bias[:nb], precision=2, suppress_small=True, max_line_width=200))


if __name__ == "__main__":
    main()
