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
With --noise, white noise is added to the archived maps (same realization as in
train_controls.py) and to the covariance; the v4b model then includes the exact
mean noise bandpowers, which is what a Monte Carlo noise debias would provide.
At f_sky = 1 there is no mask and no apodization.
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

from torch_harmonics_healpix.data_generation_test2 import add_test_noise
from torch_harmonics_healpix.harmonic_basis import spin2_basis

NSIDE, LMAX, SIGMA_P, NLB = 16, 47, 5.0, 2
KEEP = np.arange(1, 15)  # bands of the deconvolved fit, l = 4..31, as in v4b
LCUT = 38  # the coupled fit uses 2 <= l < LCUT


def peak(ell, p):
    """Benchmark spectrum C_l with its peak at multipole p."""
    return np.exp(-(ell - p) ** 2 / (2 * SIGMA_P**2)) + 1e-5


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


def alm_operator(apo, obs, purify):
    """NaMaster map -> alm operator, built one observed pixel at a time.

    Returns (A, ell), with ell the multipole of each row. A has one row per real mode (all E modes, then all B
    modes, ordered as in spin2_basis from l = 0) and one column per entry of
    ``obs``, the indices of the observed pixels in the stacked (Q, U) vector.
    """
    npix = apo.size
    A = np.empty((2, (LMAX + 1) ** 2, len(obs)))
    for j, o in enumerate(obs):
        e = np.zeros(2 * npix)
        e[o] = 1.0
        al = nmt.NmtField(apo, e.reshape(2, npix), purify_b=purify).get_alms()
        for x in (0, 1):
            A[x, :, j] = real_alm(al[x])
    ell = np.concatenate([np.full(2 * q + 1, q) for q in range(LMAX + 1)])
    return A.reshape(-1, len(obs)), np.tile(ell, 2)


def deconvolution(w, bins):
    """Matrix from the pseudo-spectra (EE, EB, BB), stacked, to all the (EE, BB) bandpowers.

    ``decouple_cell`` is linear, so its matrix follows from unit vectors.  For an
    auto-spectrum C^EB = C^BE, so these two columns are added together.
    """
    nl = LMAX + 1
    D = np.empty((4, bins.get_n_bands(), 4, nl))
    for c in range(4):
        for q in range(nl):
            u = np.zeros((4, nl))
            u[c, q] = 1
            D[:, :, c, q] = w.decouple_cell(u)
    D = np.concatenate([D[0], D[3]])
    return np.concatenate([D[:, 0], D[:, 1] + D[:, 2], D[:, 3]], axis=1)


def coupled_binning(nl):
    """Matrix from (EE, EB, BB) at l < nl to the binned EE and BB pseudo-spectra, no deconvolution."""
    edges = np.arange(2, LCUT, NLB)
    Bn = np.array([(np.arange(nl) >= q) & (np.arange(nl) < q + NLB) for q in edges]) / NLB
    zero = np.zeros_like(Bn)
    return np.block([[Bn, zero, zero], [zero, zero, Bn]])


def pseudo_spectra(alm, nl):
    """Pseudo-spectra (EE, EB, BB), stacked over l < nl, of real-mode coefficients [2 nl^2, nmaps]."""
    e, b = alm[:nl**2], alm[nl**2:]
    start, n = np.arange(nl) ** 2, 2 * np.arange(nl) + 1.0
    return np.concatenate([np.add.reduceat(x * y, start, axis=0) / n[:, None] for x, y in ((e, e), (e, b), (b, b))])


def mean_spectra(AA, nl):
    """Mean (EE, EB, BB) pseudo-spectra, stacked over l < nl, of alm with covariance AA."""
    half, start, n = nl**2, np.arange(nl) ** 2, 2 * np.arange(nl) + 1.0
    E, B = slice(0, half), slice(half, 2 * half)
    return np.concatenate([np.add.reduceat(np.diagonal(AA[i, j]), start) / n for i, j in ((E, E), (E, B), (B, B))])


def moments(M, D, nl):
    """Exact mean and covariance of D . (EE, EB, BB) pseudo-spectra for Gaussian alm of covariance M.

    With x, y in {E, B}: <C_l^xy> = tr M^xy_ll / (2l+1) and, by Wick's theorem,
    Cov(C_l^ij, C_l'^km) = sum_mm' (M^ik M^jm + M^im M^jk) / ((2l+1)(2l'+1)).
    """
    half = nl**2
    E, B = slice(0, half), slice(half, 2 * half)
    pair = [(E, E), (E, B), (B, B)]
    start, n = np.arange(nl) ** 2, 2 * np.arange(nl) + 1.0
    blk = [[None] * 3 for _ in range(3)]
    for r, (i, j) in enumerate(pair):
        for c in range(r, 3):
            k, m = pair[c]
            X = M[i, k] * M[j, m] + M[i, m] * M[j, k]
            blk[r][c] = np.add.reduceat(np.add.reduceat(X, start, axis=0), start, axis=1) / np.outer(n, n)
            blk[c][r] = blk[r][c].T
    return D @ mean_spectra(M, nl), D @ np.block(blk) @ D.T


def posterior_mean(lnl, x):
    """Mean and sd of (l_E, l_B) from ln L at the Chebyshev nodes x, [K, K, nmaps], uniform prior."""
    K, V = len(x), np.polynomial.chebyshev.chebvander
    g = np.linspace(5, 20, 301)
    T = V((g - 12.5) / 7.5, K - 1) @ np.linalg.inv(V(x, K - 1))
    est, sd = np.empty((lnl.shape[2], 2)), np.empty((lnl.shape[2], 2))
    for k in range(lnl.shape[2]):
        G = T @ lnl[:, :, k] @ T.T
        P = np.exp(np.maximum(G - G.max(), -100))
        for ax in (0, 1):
            q = P.sum(1 - ax)
            q /= q.sum()
            est[k, ax] = q @ g
            sd[k, ax] = np.sqrt(q @ (g - est[k, ax]) ** 2)
    return est, sd


def standard_fit(bandpowers, nm, noise_mean, lndet):
    """The v4b fit of deconvolved bandpowers [2 nbands, nmaps]: E and B separately, Var = 2 C_b^2 / nm.

    ``noise_mean`` are the mean noise bandpowers; ``lndet`` adds the normalization ln Var.
    """
    be = band_ell()
    nb = len(be)
    est = np.empty((bandpowers.shape[1], 2))
    for k in range(len(est)):
        for ax in (0, 1):
            o, nz = bandpowers[ax * nb:(ax + 1) * nb, k], noise_mean[ax * nb:(ax + 1) * nb]

            def chi2(q):
                t = peak(be, q).mean(1) + nz
                return np.sum((o - t) ** 2 / (2 * t**2 / nm)) + lndet * np.sum(np.log(t**2))
            est[k, ax] = minimize_scalar(chi2, bounds=(5, 20), method="bounded").x
    return est


def band_ell():
    """Multipoles of each band of the deconvolved fit, [nbands, NLB]."""
    return np.array([[2 + NLB * b, 3 + NLB * b] for b in KEEP], float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--f_sky", type=float, required=True)
    p.add_argument("--K", type=int, default=16, help="Chebyshev nodes per parameter; the paper uses 20")
    p.add_argument("--noise", type=float, default=0.0, help="white noise rms per pixel in Q and U")
    p.add_argument("--apo", type=float, default=5.0, help="C1 apodization scale in degrees")
    p.add_argument("--no_purify", action="store_true", help="switch off B-mode purification")
    p.add_argument("--coupled", action="store_true", help="calibrated fit of the spectra before deconvolution")
    p.add_argument("--ratios_only", action="store_true",
                   help="only compare exact and assumed bandpower moments, at three peak positions")
    p.add_argument("--test_sets", required=True, help="directory of the archived test2_cnn_fsky*.h5")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    with h5py.File(f"{a.test_sets}/test2_cnn_fsky{a.f_sky}.h5") as h:
        d, truth, mask = h["maps"][:], h["ell_ep_bp"][:].astype(float), h["mask"][:].astype(float)
    d = add_test_noise(d, a.noise).astype(float)
    npix, pur, nl = mask.size, not a.no_purify, LMAX + 1
    apo = nmt.mask_apodization(mask, aposize=a.apo, apotype="C1") if a.f_sky < 1 else mask
    bins = nmt.NmtBin.from_nside_linear(NSIDE, NLB)
    f0 = nmt.NmtField(apo, np.zeros((2, npix)), purify_b=pur)
    w = nmt.NmtWorkspace()
    w.compute_coupling_matrix(f0, f0, bins)
    obs = np.where(np.r_[apo, apo] > 0)[0]
    A, lrow = alm_operator(apo, obs, pur)
    nb = len(KEEP)
    D = deconvolution(w, bins)[np.r_[KEEP, KEEP + bins.get_n_bands()]]
    alm = A @ d.reshape(len(d), -1).T[obs]
    AA = a.noise**2 * (A @ A.T)  # noise covariance of the alm
    data = v4b_data = D @ pseudo_spectra(alm, nl)
    noise_mean = D @ mean_spectra(AA, nl)
    # cross-check against NaMaster itself
    f1 = nmt.NmtField(apo, d[0] * mask, purify_b=pur)
    ref = w.decouple_cell(nmt.compute_coupled_cell(f1, f1))
    ref = np.r_[ref[0][KEEP], ref[3][KEEP]]
    print("max relative mismatch with pymaster: %.1e" % (np.abs(data[:, 0] - ref) / np.abs(ref)).max())

    if a.coupled:  # only l < LCUT enters the data vector: drop the other alm rows
        rows, nl = lrow < LCUT, LCUT
        A, AA, alm, D = A[rows], AA[np.ix_(rows, rows)], alm[rows], coupled_binning(nl)
        data = D @ pseudo_spectra(alm, nl)

    # signal covariance of the alm: KE diag(C_l^EE) KE^T + KB diag(C_l^BB) KB^T
    ell, YE, YB = spin2_basis(NSIDE, LMAX)
    KE, KB = A @ YE[obs], A @ YB[obs]
    be = band_ell()
    nm = (2 * be + 1).sum(1) * np.mean(apo**2)
    os.makedirs(a.outdir, exist_ok=True)

    def assumed_vs_exact(q):
        """Ratios of the exact to the assumed rms and mean of the bandpowers at l_E = l_B = q."""
        mu, C = moments((KE * peak(ell, q)) @ KE.T + (KB * peak(ell, q)) @ KB.T + AA, D, nl)
        t = np.tile(peak(be, q).mean(1), 2)
        return np.sqrt(np.diag(C)) / (t * np.tile(np.sqrt(2 / nm), 2)), mu / t

    if a.ratios_only:
        res = dict(f_sky=a.f_sky, purify=pur, band_ell=be.mean(1).tolist(), peaks={})
        for q in (6.0, 12.5, 19.0):
            r, m = assumed_vs_exact(q)
            res["peaks"][str(q)] = dict(rms_ratio=r.tolist(), mean_ratio=m.tolist())
        with open(f"{a.outdir}/ratios_fsky{a.f_sky:g}{'' if pur else '_nopurify'}.json", "w") as f:
            json.dump(res, f, indent=1)
        print("ratios", a.f_sky, {k: [f"{x:.1f}" for x in v["rms_ratio"][:nb]] for k, v in res["peaks"].items()})
        return

    x = np.cos(np.pi * (np.arange(a.K) + 0.5) / a.K)
    nod = 12.5 + 7.5 * x
    ME = [(KE * peak(ell, q)) @ KE.T for q in nod]
    MB = [(KB * peak(ell, q)) @ KB.T for q in nod]
    lnl = np.empty((a.K, a.K, data.shape[1]))
    for i in range(a.K):
        for j in range(a.K):
            mu, C = moments(ME[i] + MB[j] + AA, D, nl)
            c = np.linalg.cholesky(C)
            r = np.linalg.solve(c, data - mu[:, None])
            lnl[i, j] = -0.5 * (r**2).sum(0) - np.log(np.diag(c)).sum()
    cal, sd = posterior_mean(lnl, x)
    fits = {"v4b": standard_fit(v4b_data, nm, noise_mean, 0.0),
            "+lnVar": standard_fit(v4b_data, nm, noise_mean, 1.0), "calibrated": cal}
    ratio, mean = (np.zeros(2 * nb), np.ones(2 * nb)) if a.coupled else assumed_vs_exact(12.5)
    pct = {k: 100 * np.abs(v - truth) / truth for k, v in fits.items()}
    tag = (f"nmt_fsky{a.f_sky:g}{f'_noise{a.noise:g}' if a.noise else ''}_K{a.K}_apo{a.apo:g}"
           + ("" if pur else "_nopurify") + ("_coupled" if a.coupled else ""))
    res = dict(vars(a), band_ell=be.mean(1).tolist(), rms_ratio=ratio.tolist(), mean_bias=(mean - 1).tolist(),
               **{f"pct_{k}": v.mean(0).tolist() for k, v in pct.items()},
               **{f"median_{k}": np.median(v, 0).tolist() for k, v in pct.items()},
               pull_std=((cal - truth) / sd).std(0).tolist())
    np.savez_compressed(f"{a.outdir}/{tag}.npz", truth=truth, sd=sd, **{k.strip("+"): v for k, v in fits.items()})
    with open(f"{a.outdir}/{tag}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(tag, {k: np.round(v.mean(0), 2).tolist() for k, v in pct.items()}, "pull std", np.round(res["pull_std"], 2))
    if not a.coupled:
        show = lambda v, p: np.array2string(v, precision=p, suppress_small=True, max_line_width=200)
        print("  E rms exact/assumed per band", show(ratio[:nb], 1))
        print("  B rms exact/assumed per band", show(ratio[nb:], 1))
        print("  mean bias E", show(mean[:nb] - 1, 2))


if __name__ == "__main__":
    main()
