#!/usr/bin/env python3
"""Probe: which NaMaster configuration yields unbiased Test-2 bandpowers
at NSIDE=16?

v2 (after the band-indexing fix): NmtBin.from_nside_linear(nside, nlb)
drops l=0,1 (zero for spin-2 fields) -- its bin b covers
l = 2 + nlb*b .. 2 + nlb*b + nlb - 1 (23 bins for nside=16, nlb=2,
effective ells 2.5, 4.5, ...). The first version of this probe (and of
run_mcmc_namaster_v4.py) assumed bin b covers l = [nlb*b, nlb*b+nlb),
a 2-ell misalignment that fully explains the ~100% "bias" found earlier.

This probe now validates the corrected alignment and checks residual
effects of purification, apodisation, band width, and the decoupling
route on one fixed-peak map ensemble (ell_ep = ell_bp = 12.5):
  - (mean - model)/model per band,
  - peak position fitted from the ensemble-MEAN bandpowers,
  - mean per-band scatter,
  - production config: nmt.gaussian_covariance vs empirical covariance.

Variants:
  apo5_purify_nlb2     production config (corrected alignment)
  apo5_nopurify_nlb2   purification off (EE unchanged, BB differs)
  sharp_nopurify_nlb2  no apodisation (purify_b needs an apodised mask)
  apo10_purify_nlb2    10 deg apodisation
  apo5_purify_nlb4     wider bands
  apo5_purify_nlb8     wider bands
  apo5_purify_unbinned nlb=1 decoupling, then band-averaged by hand
  apo5_fullmaster      library one-shot (50 maps), manual-path cross-check
"""
import argparse
import importlib.util
import inspect
import json
import os
import sys

import numpy as np
import healpy as hp
import pymaster as nmt
from scipy.optimize import minimize_scalar

_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "src", "torch_harmonics_healpix",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_dg = _load("data_generation", os.path.join(_SRC, "data_generation.py"))
_dg2 = _load("data_generation_test2",
             os.path.join(_SRC, "data_generation_test2.py"))

NSIDE, LMAX, SIGMA_P, FIXED = _dg.NSIDE, _dg.LMAX, _dg.SIGMA_P, 12.5
generate_polarization_map = _dg2.generate_polarization_map
create_sky_mask = _dg2.create_sky_mask

VARIANTS = [
    # name, apo_deg (None=sharp), purify, nlb
    ("apo5_purify_nlb2", 5.0, True, 2),
    ("apo5_nopurify_nlb2", 5.0, False, 2),
    ("sharp_nopurify_nlb2", None, False, 2),
    ("apo10_purify_nlb2", 10.0, True, 2),
    ("apo5_purify_nlb4", 5.0, True, 4),
    ("apo5_purify_nlb8", 5.0, True, 8),
    ("apo5_purify_unbinned", 5.0, True, 1),
    ("apo5_fullmaster", 5.0, True, 2),  # library one-shot, 50 maps
]


def model_bands(band_ells, ell_peak=FIXED, sigma_p=SIGMA_P):
    return np.array([
        np.mean(np.exp(-((np.asarray(b) - ell_peak) ** 2)
                       / (2 * sigma_p ** 2)) + 1e-5)
        for b in band_ells
    ])


def band_grid(nlb):
    """Bands of NmtBin.from_nside_linear(NSIDE, nlb): bin b covers
    l = 2 + nlb*b .. min(2 + nlb*b + nlb - 1, 3*NSIDE - 1).
    Keep bins with min l < 2*NSIDE (the production band set).
    Returns (band_idx, ells)."""
    idx, ells = [], []
    b = 0
    while 2 + nlb * b < 2 * NSIDE:
        band = list(range(2 + nlb * b,
                          min(2 + nlb * b + nlb, 3 * NSIDE)))
        idx.append(b)
        ells.append(band)
        b += 1
    return idx, ells


def fit_peak(cl_b, band_ells):
    def chi2(pk):
        return np.sum((cl_b - model_bands(band_ells, pk)) ** 2)
    return minimize_scalar(chi2, bounds=(5, 20), method="bounded").x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fsky", type=float, nargs="*", default=[0.5, 0.05])
    p.add_argument("--n_maps", type=int, default=300)
    p.add_argument("--output", type=str,
                   default="results_v4b/namaster_bias_probe.json")
    args = p.parse_args()

    out = {"pymaster": nmt.__version__, "n_maps": args.n_maps,
           "fixed_ell": FIXED, "band_convention": "bin b covers l=2+nlb*b",
           "fsky": {}}
    print("pymaster", nmt.__version__, flush=True)
    print("gaussian_covariance signature:",
          inspect.signature(nmt.gaussian_covariance), flush=True)

    for f_sky in args.fsky:
        print(f"\n########## f_sky = {f_sky} ##########", flush=True)
        rng_maps = np.random.default_rng(101)
        maps = [generate_polarization_map(FIXED, FIXED, NSIDE, LMAX,
                                          SIGMA_P, 0.0, rng_maps)
                for _ in range(args.n_maps)]
        mask = create_sky_mask(f_sky, NSIDE,
                               np.random.default_rng(123)).astype(np.float64)
        npix = hp.nside2npix(NSIDE)
        res_f = {}

        for name, apo, purify, nlb in VARIANTS:
            try:
                if apo is None:
                    mask_w = mask.copy()
                else:
                    mask_w = nmt.mask_apodization(mask, aposize=apo,
                                                  apotype="C1")
                f_sky_eff = float(np.mean(mask_w ** 2))
                bins = nmt.NmtBin.from_nside_linear(NSIDE, nlb)
                n_bins_tot = len(bins.get_effective_ells())
                f_tmp = nmt.NmtField(mask_w, [np.zeros(npix)] * 2,
                                     purify_b=purify)
                ws = nmt.NmtWorkspace()
                ws.compute_coupling_matrix(f_tmp, f_tmp, bins)

                # reporting grid: production nlb=2 bands for the
                # unbinned/fullmaster routes, own bands otherwise
                grid_nlb = 2 if name in ("apo5_purify_unbinned",
                                         "apo5_fullmaster") else nlb
                idx, ells = band_grid(grid_nlb)
                n_used = 50 if name == "apo5_fullmaster" else args.n_maps
                ee = np.zeros((n_used, len(ells)))
                bb = np.zeros((n_used, len(ells)))
                for i, (q, u) in enumerate(maps[:n_used]):
                    f2 = nmt.NmtField(mask_w,
                                      [q.astype(np.float64), u.astype(np.float64)],
                                      purify_b=purify)
                    if name == "apo5_fullmaster":
                        cl = nmt.compute_full_master(f2, f2, bins)
                    else:
                        cl_c = nmt.compute_coupled_cell(f2, f2)
                        cl = ws.decouple_cell(cl_c)
                    cl_ee, cl_bb = cl[0], cl[3]
                    if name == "apo5_purify_unbinned":
                        # nlb=1 decoupling: bin j <-> l = 2 + j;
                        # hand-average into the production nlb=2 bands
                        ee[i] = [np.mean(cl_ee[b[0] - 2: b[-1] - 1])
                                 for b in ells]
                        bb[i] = [np.mean(cl_bb[b[0] - 2: b[-1] - 1])
                                 for b in ells]
                    else:
                        ee[i] = cl_ee[idx]
                        bb[i] = cl_bb[idx]
                print(f"{name}: n_bins_tot={n_bins_tot} band ells_min = "
                      + np.array2string(np.array([b[0] for b in ells]),
                                        max_line_width=110), flush=True)

                mdl = model_bands(ells)
                info = mdl > 0.1
                r = {"f_sky_eff": f_sky_eff, "n_bins_tot": n_bins_tot}
                for spec, arr in [("ee", ee), ("bb", bb)]:
                    bias = arr.mean(axis=0) / mdl - 1
                    scatter = np.sqrt(arr.var(axis=0, ddof=1))
                    peak_from_mean = fit_peak(arr.mean(axis=0), ells)
                    r[spec] = {
                        "bias": bias.tolist(),
                        "mean_abs_bias_informative":
                            float(np.mean(np.abs(bias[info]))),
                        "scatter_mean_informative":
                            float(np.mean(scatter[info])),
                        "peak_from_mean": float(peak_from_mean),
                    }
                    print(f"{name:22s} {spec}: |bias|inf="
                          f"{np.mean(np.abs(bias[info])):6.3f}  "
                          f"scatter={np.mean(scatter[info]):.4f}  "
                          f"peak(mean)={peak_from_mean:6.2f}  "
                          f"bias={np.array2string(bias, precision=2, max_line_width=110)}",
                          flush=True)

                # analytical covariance for the production configuration
                if name == "apo5_purify_nlb2":
                    try:
                        cl_th = np.exp(-((np.arange(LMAX + 1) - FIXED) ** 2)
                                       / (2 * SIGMA_P ** 2)) + 1e-5
                        cl_z = np.zeros(LMAX + 1)
                        cwsp = nmt.NmtCovarianceWorkspace(f_tmp, f_tmp)
                        cov = nmt.gaussian_covariance(
                            cwsp, 2, 2, 2, 2,
                            cl_th, cl_z, cl_z, cl_th, ws, ws)
                        print(f"  gaussian_covariance shape: {cov.shape}",
                              flush=True)
                        if cov.shape[0] == 4 * n_bins_tot:
                            cov_ee = cov[:n_bins_tot, :n_bins_tot]
                            cov_bb = cov[3 * n_bins_tot:,
                                         3 * n_bins_tot:]
                        else:
                            cov_ee = cov_bb = cov
                        emp_ee = np.cov(ee.T)
                        emp_bb = np.cov(bb.T)
                        rat_ee = np.diag(cov_ee)[idx] / np.diag(emp_ee)
                        rat_bb = np.diag(cov_bb)[idx] / np.diag(emp_bb)
                        print(f"  cov analytic/empirical diag EE: "
                              f"{np.array2string(rat_ee, precision=2, max_line_width=110)}",
                              flush=True)
                        print(f"  cov analytic/empirical diag BB: "
                              f"{np.array2string(rat_bb, precision=2, max_line_width=110)}",
                              flush=True)
                        # full-matrix check (whitened empirical cov)
                        w_ee = emp_ee[np.ix_(idx, idx)] if emp_ee.shape[0] != len(idx) else emp_ee
                        r["cov_ratio_ee"] = rat_ee.tolist()
                        r["cov_ratio_bb"] = rat_bb.tolist()
                        r["cov_shape"] = list(cov.shape)
                    except Exception as e:  # noqa: BLE001
                        print(f"  gaussian_covariance FAILED: {e}", flush=True)
                        r["cov_error"] = str(e)

                res_f[name] = r
            except Exception as e:  # noqa: BLE001
                print(f"{name}: FAILED: {e}", flush=True)
                res_f[name] = {"error": str(e)}

        out["fsky"][str(f_sky)] = res_f
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)

    print("\nDone.")


if __name__ == "__main__":
    main()
