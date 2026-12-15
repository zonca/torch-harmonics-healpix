#!/usr/bin/env python3
"""Diagnostic: what limits the NaMaster Test-2 baseline (22-44% errors)?

Three candidate explanations:
  (a) bias in the deconvolved/purified bandpowers at NSIDE=16,
  (b) covariance underestimated by the Efstathiou diagonal formula
      2 C_model^2 / (f_sky_eff * N_modes) -> suboptimal chi^2 fit,
  (c) intrinsic bandpower noise (nothing wrong; the CNN just wins),
plus (d) optimizer pathologies in minimize_scalar.

For each f_sky:
  A. FIXED-peak ensemble (n_fix maps at ell_ep = ell_bp = 12.5):
     - per-band bias: mean(deconvolved bandpowers) - band-averaged model
     - empirical covariance; ratio of its diagonal to the Efstathiou formula
  B. BENCHMARK-sequence ensemble (n_bench maps, identical rng sequence to
     run_mcmc_namaster_v4):
     - chi2/dof at the TRUE peaks (diagonal vs empirical covariance)
     - refits: diagonal chi^2 (current method), full-covariance chi^2,
       and dense-grid argmin for both -> mean/median % errors
"""
import argparse
import json
import os
import sys

import numpy as np
import healpy as hp
import pymaster as nmt
from scipy.optimize import minimize_scalar

# The data_generation modules are torch-free, but the package __init__
# imports torch (healpix_resample); load them by file path so this
# CPU-only diagnostic runs in a torch-less environment.
import importlib.util


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "src", "torch_harmonics_healpix",
)
_dg = _load_mod("data_generation", os.path.join(_SRC, "data_generation.py"))
_dg2 = _load_mod("data_generation_test2",
                 os.path.join(_SRC, "data_generation_test2.py"))

NSIDE, LMAX, SIGMA_P = _dg.NSIDE, _dg.LMAX, _dg.SIGMA_P
LEP_MIN, LEP_MAX = _dg2.LEP_MIN, _dg2.LEP_MAX
LBP_MIN, LBP_MAX = _dg2.LBP_MIN, _dg2.LBP_MAX
generate_polarization_map = _dg2.generate_polarization_map
create_sky_mask = _dg2.create_sky_mask

# Constants and band layout mirroring run_mcmc_namaster_v4 (kept in sync
# with that script).
APO_SIZE_DEG = 5.0
NLB = 2


def build_bands(nside):
    band_idx, ells = [], []
    n_bands = (3 * nside + NLB - 1) // NLB
    for bnd in range(n_bands):
        band_ells = [NLB * bnd + i for i in range(NLB)
                     if NLB * bnd + i <= 3 * nside - 1]
        if 2 <= band_ells[0] < 2 * nside:
            band_idx.append(bnd)
            ells.append(band_ells)
    return band_idx, ells


def decouple_bands(q, u, mask_apo, workspace, band_idx):
    f2 = nmt.NmtField(mask_apo, [q.astype(np.float64), u.astype(np.float64)],
                      purify_b=True)
    cl_c = nmt.compute_coupled_cell(f2, f2)
    cl = workspace.decouple_cell(cl_c)
    return cl[0][band_idx], cl[3][band_idx]  # EE, BB binned


def model_bands(ell_peak, ells, sigma_p=SIGMA_P):
    return np.array([
        np.mean(np.exp(-((np.asarray(b) - ell_peak) ** 2) / (2 * sigma_p ** 2)) + 1e-5)
        for b in ells
    ])


def fit(ell_min, ell_max, chi2_fn, grid=False):
    if grid:
        g = np.linspace(ell_min, ell_max, 1201)
        return g[np.argmin([chi2_fn(x) for x in g])]
    r = minimize_scalar(chi2_fn, bounds=(ell_min, ell_max), method="bounded")
    return r.x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fsky", type=float, nargs="*", default=[0.5, 0.05])
    p.add_argument("--n_fix", type=int, default=500,
                   help="maps in the fixed-peak ensemble (covariance)")
    p.add_argument("--n_bench", type=int, default=300,
                   help="maps in the benchmark-sequence ensemble (refits)")
    p.add_argument("--fixed_ell", type=float, default=12.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str,
                   default="results_v4b/namaster_cov_diagnostic.json")
    args = p.parse_args()

    nside, lmax = NSIDE, LMAX
    b = nmt.NmtBin.from_nside_linear(nside, NLB)
    band_idx, ells = build_bands(nside)
    nb = len(band_idx)
    n_modes = np.array([sum(2 * le + 1 for le in band) for band in ells], float)
    print(f"bands: {nb}, l={ells[0][0]}..{ells[-1][-1]}", flush=True)
    print("pymaster", nmt.__version__, flush=True)

    out = {"pymaster": nmt.__version__, "n_fix": args.n_fix,
           "n_bench": args.n_bench, "fixed_ell": args.fixed_ell,
           "fsky": {}}

    for f_sky in args.fsky:
        print(f"\n===== f_sky = {f_sky} =====", flush=True)
        # --- setup identical to run_mcmc_namaster_v4 -------------------
        rng = np.random.default_rng(args.seed)
        ell_ep_true = rng.uniform(LEP_MIN, LEP_MAX, args.n_bench).astype(np.float32)
        ell_bp_true = rng.uniform(LBP_MIN, LBP_MAX, args.n_bench).astype(np.float32)
        mask = create_sky_mask(f_sky, nside, rng).astype(np.float32)
        mask_apo = nmt.mask_apodization(mask, aposize=APO_SIZE_DEG, apotype="C1")
        f_sky_eff = float(np.mean(mask_apo ** 2))
        f_tmp = nmt.NmtField(mask_apo,
                             [np.zeros(hp.nside2npix(nside))] * 2, purify_b=True)
        ws = nmt.NmtWorkspace()
        ws.compute_coupling_matrix(f_tmp, f_tmp, b)
        print(f"f_sky_eff = {f_sky_eff:.4f}", flush=True)

        # --- A: fixed-peak ensemble -> bias + empirical covariance -----
        rng_fix = np.random.default_rng(args.seed + 1)
        ee_fix = np.zeros((args.n_fix, nb))
        bb_fix = np.zeros((args.n_fix, nb))
        for i in range(args.n_fix):
            q, u = generate_polarization_map(args.fixed_ell, args.fixed_ell,
                                             nside, lmax, SIGMA_P, 0.0, rng_fix)
            ee_fix[i], bb_fix[i] = decouple_bands(q, u, mask_apo, ws, band_idx)
        mdl = model_bands(args.fixed_ell, ells)
        ee_bias = ee_fix.mean(axis=0) - mdl
        bb_bias = bb_fix.mean(axis=0) - mdl
        ee_cov = np.cov(ee_fix.T)
        bb_cov = np.cov(bb_fix.T)
        var_efst = 2 * mdl ** 2 / (f_sky_eff * n_modes)
        var_ratio_ee = np.diag(ee_cov) / var_efst
        var_ratio_bb = np.diag(bb_cov) / var_efst
        print(f"EE bias/model (per band): "
              f"{np.array2string(ee_bias / mdl, precision=2)}", flush=True)
        print(f"BB bias/model (per band): "
              f"{np.array2string(bb_bias / mdl, precision=2)}", flush=True)
        print(f"var ratio emp/Efstathiou EE: {np.array2string(var_ratio_ee, precision=1)}",
              flush=True)
        print(f"var ratio emp/Efstathiou BB: {np.array2string(var_ratio_bb, precision=1)}",
              flush=True)

        # --- B: benchmark-sequence ensemble -> chi2/dof + refits -------
        ee = np.zeros((args.n_bench, nb))
        bb = np.zeros((args.n_bench, nb))
        for i in range(args.n_bench):
            q, u = generate_polarization_map(ell_ep_true[i], ell_bp_true[i],
                                             nside, lmax, SIGMA_P, 0.0, rng)
            ee[i], bb[i] = decouple_bands(q, u, mask_apo, ws, band_idx)

        inv_cov_ee = np.linalg.pinv(ee_cov, rcond=1e-10)
        inv_cov_bb = np.linalg.pinv(bb_cov, rcond=1e-10)

        def chi2_diag(cl_b, peak, use="ee"):
            m = model_bands(peak, ells)
            var = 2 * m ** 2 / (f_sky_eff * n_modes)
            return np.sum((cl_b - m) ** 2 / var)

        def chi2_cov(cl_b, peak, inv_cov):
            d = cl_b - model_bands(peak, ells)
            return float(d @ inv_cov @ d)

        res = {"f_sky_eff": f_sky_eff,
               "ee_bias_over_model": (ee_bias / mdl).tolist(),
               "bb_bias_over_model": (bb_bias / mdl).tolist(),
               "var_ratio_ee": var_ratio_ee.tolist(),
               "var_ratio_bb": var_ratio_bb.tolist()}

        for name, arr, true, inv_cov in [
            ("ee", ee, ell_ep_true, inv_cov_ee),
            ("bb", bb, ell_bp_true, inv_cov_bb),
        ]:
            lo, hi = (LEP_MIN, LEP_MAX) if name == "ee" else (LBP_MIN, LBP_MAX)
            chi2_true_diag = np.array([chi2_diag(arr[i], true[i])
                                       for i in range(args.n_bench)])
            chi2_true_cov = np.array([chi2_cov(arr[i], true[i], inv_cov)
                                      for i in range(args.n_bench)])
            print(f"{name}: chi2/dof at truth, diag = "
                  f"{chi2_true_diag.mean() / nb:.2f}, emp-cov = "
                  f"{chi2_true_cov.mean() / nb:.2f}", flush=True)

            methods = {
                "diag_scalar": lambda c, i: fit(lo, hi,
                                                lambda pk: chi2_diag(c[i], pk)),
                "diag_grid": lambda c, i: fit(lo, hi,
                                              lambda pk: chi2_diag(c[i], pk), grid=True),
                "empcov_scalar": lambda c, i: fit(lo, hi,
                                                  lambda pk: chi2_cov(c[i], pk, inv_cov)),
                "empcov_grid": lambda c, i: fit(lo, hi,
                                                lambda pk: chi2_cov(c[i], pk, inv_cov),
                                                grid=True),
            }
            res[name] = {"chi2dof_truth_diag": float(chi2_true_diag.mean() / nb),
                         "chi2dof_truth_empcov": float(chi2_true_cov.mean() / nb)}
            for mname, fn in methods.items():
                pred = np.array([fn(arr, i) for i in range(args.n_bench)])
                err = np.abs(pred - true) / true * 100
                res[name][mname] = {"mean_pct": float(err.mean()),
                                    "median_pct": float(np.median(err))}
                print(f"  {name} {mname:14s}: mean {err.mean():5.2f}%  "
                      f"median {np.median(err):5.2f}%", flush=True)

        out["fsky"][str(f_sky)] = res
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)

    print("\nDone.")


if __name__ == "__main__":
    main()
