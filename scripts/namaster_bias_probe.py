#!/usr/bin/env python3
"""Probe: which NaMaster configuration yields unbiased Test-2 bandpowers
at NSIDE=16?

namaster_cov_diagnostic found the production configuration (C1 5 deg
apodisation, purify_b, nlb=2) gives deconvolved bandpowers biased up to
~100% at f_sky=0.5. This probe runs controlled variants on ONE fixed-peak
map ensemble (ell_ep = ell_bp = 12.5) and reports per variant:

  - (mean - model)/model per band,
  - mean |bias| over informative bands (model > 0.1),
  - peak position fitted from the ensemble-MEAN bandpowers (the systematic
    offset in the quantity the benchmark estimates),
  - mean per-band scatter (sqrt of empirical variance diagonal),
  - production config only: nmt.gaussian_covariance vs the empirical
    covariance (shape + diagonal ratios) to wire the covariance-aware
    production likelihood.

Variants:
  apo5_purify_nlb2     production config (baseline)
  apo5_nopurify_nlb2   purification off (EE unchanged, BB differs)
  sharp_nopurify_nlb2  no apodisation (purify_b needs an apodised mask)
  apo2_purify_nlb2     2 deg apodisation
  apo10_purify_nlb2    10 deg apodisation
  apo5_purify_nlb4     wider bands
  apo5_purify_nlb8     wider bands
  apo5_purify_lmax31   bins only to l = 2*nside-1 (drops the aliased tail
                       from the coupling matrix)
  apo5_purify_unbinned nlb=1 decoupling, then band-averaged by hand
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
    # name, apo_deg (None=sharp), purify, nlb, lmax_cap (None=3*nside-1)
    ("apo5_purify_nlb2", 5.0, True, 2, None),
    ("apo5_nopurify_nlb2", 5.0, False, 2, None),
    ("sharp_nopurify_nlb2", None, False, 2, None),
    ("apo2_purify_nlb2", 2.0, True, 2, None),
    ("apo10_purify_nlb2", 10.0, True, 2, None),
    ("apo5_purify_nlb4", 5.0, True, 4, None),
    ("apo5_purify_nlb8", 5.0, True, 8, None),
    ("apo5_purify_lmax31", 5.0, True, 2, 2 * NSIDE - 1),
    ("apo5_purify_unbinned", 5.0, True, 1, None),
    ("apo5_fullmaster", 5.0, True, 2, None),  # library one-shot, 50 maps
]


def model_bands(band_ells, ell_peak=FIXED, sigma_p=SIGMA_P):
    return np.array([
        np.mean(np.exp(-((np.asarray(b) - ell_peak) ** 2)
                       / (2 * sigma_p ** 2)) + 1e-5)
        for b in band_ells
    ])


def band_grid(nlb, lmax_cap):
    """Bands with min l in [2, 2*nside): (indices, ells)."""
    top = (lmax_cap or 3 * NSIDE - 1) + 1
    idx, ells = [], []
    for start in range(0, top, nlb):
        band = list(range(start, min(start + nlb, top)))
        if 2 <= band[0] < 2 * NSIDE:
            idx.append(len(idx))
            ells.append(band)
    return idx, ells


def make_bins(nlb, lmax_cap):
    if lmax_cap is None:
        return nmt.NmtBin.from_nside_linear(NSIDE, nlb)
    edges = list(range(0, lmax_cap + 1, nlb))
    return nmt.NmtBin.from_edges(np.array(edges), is_cumulative=True)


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
           "fixed_ell": FIXED, "fsky": {}}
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

        for name, apo, purify, nlb, lmax_cap in VARIANTS:
            try:
                if apo is None:
                    mask_w = mask.copy()
                else:
                    mask_w = nmt.mask_apodization(mask, aposize=apo,
                                                  apotype="C1")
                f_sky_eff = float(np.mean(mask_w ** 2))
                bins = make_bins(nlb, lmax_cap)
                f_tmp = nmt.NmtField(mask_w, [np.zeros(npix)] * 2,
                                     purify_b=purify)
                ws = nmt.NmtWorkspace()
                ws.compute_coupling_matrix(f_tmp, f_tmp, bins)

                grid_nlb = 2 if name in ("apo5_purify_unbinned",
                                         "apo5_fullmaster") else nlb
                idx, ells = band_grid(grid_nlb, lmax_cap)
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
                        ee[i] = [np.mean(cl_ee[b]) for b in ells]
                        bb[i] = [np.mean(cl_bb[b]) for b in ells]
                    else:
                        sel = [b[0] // nlb for b in ells]
                        ee[i] = cl_ee[sel]
                        bb[i] = cl_bb[sel]
                print(f"{name}: band ells_min = "
                      + np.array2string(np.array([b[0] for b in ells]),
                                        max_line_width=110), flush=True)

                mdl = model_bands(ells)
                info = mdl > 0.1
                r = {"f_sky_eff": f_sky_eff}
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
                        cwsp = nmt.NmtCovarianceWorkspace()
                        cwsp.compute_coupling_coefficients(f_tmp, f_tmp)
                        cov = nmt.gaussian_covariance(
                            cwsp, 2, 2, cl_th, cl_z, cl_z, cl_th, ws, ws)
                        print(f"  gaussian_covariance shape: {cov.shape}",
                              flush=True)
                        nb_tot = cov.shape[0] // 4 if cov.shape[0] % 4 == 0 \
                            else cov.shape[0]
                        if cov.shape[0] == 4 * (3 * NSIDE) // 2:
                            cov_ee = cov[:cov.shape[0] // 4, :cov.shape[0] // 4]
                            cov_bb = cov[3 * cov.shape[0] // 4:,
                                         3 * cov.shape[0] // 4:]
                        else:
                            cov_ee = cov_bb = cov
                        sel = [b[0] // nlb for b in ells]
                        emp_ee = np.cov(ee.T)
                        emp_bb = np.cov(bb.T)
                        rat_ee = np.diag(cov_ee)[sel] / np.diag(emp_ee)
                        rat_bb = np.diag(cov_bb)[sel] / np.diag(emp_bb)
                        print(f"  cov analytic/empirical diag EE: "
                              f"{np.array2string(rat_ee, precision=2, max_line_width=110)}",
                              flush=True)
                        print(f"  cov analytic/empirical diag BB: "
                              f"{np.array2string(rat_bb, precision=2, max_line_width=110)}",
                              flush=True)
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
