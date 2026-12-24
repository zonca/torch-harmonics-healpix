#!/usr/bin/env python3
"""Collect the statistics of every estimator into RESULTS/summary.json.

Usage: python paper/summarize.py [RESULTS]      (default: paper/results)

Inputs (per-map estimates, so that all the statistics are paired):
  networks/t*_pred.npz   train.py
  exact/exact_*.npz      exact_posterior.py
  nmt/nmt_*.json         pseudo_spectrum_fits.py

Error metric: mean over maps (and over E and B in Test 2) of |est - true| / true
in per cent.  "seed" is the standard deviation over training seeds, "sem" the
standard error of the mean from the finite test set, "bias" the mean signed
fractional error, "vs_exact" the ratio to the exact posterior mean.  Paired
comparisons bootstrap the test maps, averaging over seeds first.
"""

import glob
import json
import os
import re
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "paper/results"
RNG = np.random.default_rng(0)


def pct(est, true):
    """Absolute fractional error in per cent."""
    return 100 * np.abs(est - true) / true


def stats(est, true):
    """Error statistics of one estimator on one test set; arrays are [maps, parameters]."""
    e = pct(est, true)
    slope = [float(np.polyfit(true[:, k], est[:, k], 1)[0]) for k in range(true.shape[1])]
    return dict(err=float(e.mean()), per_par=e.mean(0).tolist(), median=float(np.median(e)),
                sem=float(e.mean(1).std(ddof=1) / len(e) ** 0.5),
                bias=float((100 * (est - true) / true).mean()),
                rms=float(np.sqrt((((est - true) / true) ** 2).mean()) * 100), slope=slope)


def val_test_pull(z):
    """Test minus validation error over its standard error.

    Validation maps are simulated during training and test maps are archived.  A large
    value means that the two sets do not follow the same distribution.
    """
    v, t = (pct(z[f"{k}_pred"], z[f"{k}_true"]).mean(1) for k in ("val", "test"))
    return float((t.mean() - v.mean()) / np.hypot(v.std() / len(v) ** 0.5, t.std() / len(t) ** 0.5))


def final_fits(nmt):
    """The forward-modeled (coupled, purified) fit quoted for each Test 2 configuration.

    It is the one with the most Chebyshev nodes.  "change" is the difference in error, in
    percentage points, from the next coarser run, the measure of convergence.  When the
    nodes are too few the interpolated likelihood oscillates and the pulls explode, so
    fits with a pull rms above 2 are left out.
    """
    runs: dict = {}
    for k, v in nmt.items():
        m = re.fullmatch(r"fsky([\d.]+)(?:_noise([\d.]+))?_K(\d+)_apo5_coupled", k)
        if m:
            runs.setdefault(f"t2_fsky{m[1]}_noise{m[2] or 0}", []).append((int(m[3]), v))
    out = {}
    for cfg, r in runs.items():
        r = sorted((q for q in r if max(q[1]["pull_std"]) < 2), key=lambda q: q[0])
        if not r:
            print(f"fit {cfg}: LEFT OUT, no run with enough Chebyshev nodes")
        else:
            out[cfg] = dict(K=r[-1][0], err=r[-1][1]["calibrated"], standard=r[-1][1]["standard"],
                            pull_std=r[-1][1]["pull_std"],
                            change=r[-1][1]["calibrated"] - r[-2][1]["calibrated"] if len(r) > 1 else None)
    return out


def main():
    exact, reg = {}, {}
    for f in glob.glob(f"{ROOT}/exact/*.npz"):
        m = re.search(r"exact_t(\d)_fsky([\d.]+)_noise([\d.]+(?:_nside\d+)?)_K(\d+)_reg([\de.-]+)\.npz", f)
        key = f"t{m[1]}_fsky{m[2]}_noise{m[3]}"
        reg[key, int(m[4]), float(m[5])] = f
        if float(m[5]) != 1e-4:
            continue
        if key not in exact or int(m[4]) > exact[key][0]:
            exact[key] = (int(m[4]), np.load(f))
    out = {"exact": {}, "net": {}, "paired": {}, "nmt": {}, "val_test_pull": {}}
    for k, (K, z) in sorted(exact.items()):
        pull = (z["mean"] - z["truth"]) / z["sd"]
        out["exact"][k] = dict(stats(z["mean"], z["truth"]), K=K, pull_std=pull.std(0).tolist())

    # largest effect of the estimator choice and of the regularization, percentage points
    errs = lambda z, k: pct(z[k], z["truth"]).mean()
    dm = max(abs(errs(z, "mean") - errs(z, "med")) for _, z in exact.values())
    dr = [abs(errs(np.load(f), "mean") - errs(np.load(reg[c, K, 1e-4]), "mean"))
          for (c, K, r), f in reg.items() if r == 1e-3 and (c, K, 1e-4) in reg]
    out["extra"] = {"MedianDiff": f"{dm:.2f}", "RegDiff": f"{max(dr):.2f}" if dr else "TBD"}

    runs: dict = {}
    for f in sorted(glob.glob(f"{ROOT}/networks/*_pred.npz")):
        m = re.match(r"(t\d)_([a-z0-9]+)_([a-z0-9]+)_(fsky[\d.]+_noise[\d.]+(?:_nside\d+)?)_seed(\d+)_pred", os.path.basename(f))
        z = np.load(f)
        runs.setdefault((m[1], m[4], m[2], m[3]), []).append((int(m[5]), z["test_pred"], z["test_true"]))
        if "val_pred" in z:
            q = val_test_pull(z)
            out["val_test_pull"][os.path.basename(f)[:-9]] = q
            if abs(q) > 4:
                print(f"WARNING {os.path.basename(f)[:-9]}: validation and test errors differ by {q:.1f} sigma")
    per_map: dict = {}
    for (t, cfg, arch, protocol), r in runs.items():
        true = r[0][2]
        s = [stats(q, true) for _, q, _ in r]
        errs = [x["err"] for x in s]
        key = f"{t}_{cfg}"
        d = dict(err=float(np.mean(errs)), seed=float(np.std(errs, ddof=1)) if len(errs) > 1 else None,
                 n_seeds=len(errs), by_seed={str(q[0]): e for q, e in zip(r, errs)}, per_par=np.mean([x["per_par"] for x in s], 0).tolist(),
                 per_par_seed=np.std([x["per_par"] for x in s], 0, ddof=1).tolist() if len(errs) > 1 else None,
                 median=float(np.mean([x["median"] for x in s])), sem=float(np.mean([x["sem"] for x in s])),
                 bias=float(np.mean([x["bias"] for x in s])), rms=float(np.mean([x["rms"] for x in s])),
                 slope=np.mean([x["slope"] for x in s], 0).tolist())
        e = np.mean([pct(q, true).mean(1) for _, q, _ in r], 0)
        per_map.setdefault(key, {})[f"{arch}_{protocol}"] = e
        if key in exact:
            z = exact[key][1]
            assert np.allclose(z["truth"], true, atol=1e-5)
            per_map[key]["exact"] = pct(z["mean"], z["truth"]).mean(1)
            d["vs_exact"] = d["err"] / out["exact"][key]["err"]
            # scatter of the network around the exact posterior mean, and its share of the total
            d["rms_about_exact"] = float(np.mean([np.sqrt((((q - z["mean"]) / true) ** 2).mean()) * 100 for _, q, _ in r]))
        out["net"].setdefault(key, {})[f"{arch}_{protocol}"] = d

    for key, v in per_map.items():
        names = sorted(v)
        n = len(v[names[0]])
        idx = RNG.integers(0, n, size=(4000, n))
        boot = {a: v[a][idx].mean(1) for a in names}
        out["paired"][key] = {
            f"{a}/{b}": [float(v[a].mean() / v[b].mean())] + np.percentile(boot[a] / boot[b], [2.5, 97.5]).tolist()
            for a in names for b in names if a != b}

    for f in sorted(glob.glob(f"{ROOT}/nmt/nmt_*.json")):
        with open(f) as h:
            j = json.load(h)
        out["nmt"][os.path.basename(f)[4:-5]] = {
            "standard": float(np.mean(j["pct_standard"])), "lnvar": float(np.mean(j["pct_+lnVar"])),
            "calibrated": float(np.mean(j["pct_calibrated"])), "calibrated_par": j["pct_calibrated"],
            "pull_std": j["pull_std"], "rms_ratio": j["rms_ratio"], "mean_bias": j["mean_bias"]}
    out["fit"] = final_fits(out["nmt"])
    with open(f"{ROOT}/summary.json", "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for key in sorted(out["net"]):
        ex = out["exact"].get(key, {}).get("err")
        print(f"{key}  exact {ex:.2f}" if ex else key)
        for a, d in sorted(out["net"][key].items(), key=lambda q: q[1]["err"]):
            print(f"   {a:20s} {d['err']:6.2f} +- {d['seed'] or 0:.2f}  sem {d['sem']:.2f}  bias {d['bias']:+.2f}  "
                  f"slope {np.round(d['slope'], 3)}  x{d.get('vs_exact', float('nan')):.2f} (n={d['n_seeds']})")
    for k, d in sorted(out["fit"].items()):
        print(f"fit {k}: {d['err']:.2f} (K={d['K']}, change {d['change'] if d['change'] is None else round(d['change'], 3)})")
    for k, d in out["nmt"].items():
        print(f"nmt {k}: standard {d['standard']:.1f} +lnVar {d['lnvar']:.1f} calibrated {d['calibrated']:.2f} pull {np.round(d['pull_std'], 2)}")


if __name__ == "__main__":
    main()
