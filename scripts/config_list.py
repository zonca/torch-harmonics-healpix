#!/usr/bin/env python3
"""Print the control-campaign configurations, one train_controls.py argument line each.

Usage: python scripts/config_list.py {gpu,cpu,mlp,names}

  gpu   SpectralCNN: spin-2 front end for polarization (Tests 2 and 3), scalar maps for Test 1
  cpu   NNhealpix re-implementation
  mlp   regression on the pseudo-spectra
  names the names of all the runs, as train_controls.py calls their files

The Test 1 SpectralCNN on fresh maps is the released v4b campaign and is not repeated.
"""
import sys

FSKY, SEEDS = ("1.0", "0.5", "0.2", "0.1", "0.05"), (42, 123, 777)
R = ("fixed", "fresh")


def t(test, arch, regime, fsky="1.0", noise="0"):
    """Argument lines of one configuration, one per seed."""
    return [f"--test {test} --arch {arch} --regime {regime} --f_sky {fsky} --noise {noise} --seed {s}"
            for s in SEEDS]


def gpu():
    out = [t(2, "spin2", r, f) for r in ("fresh", "fixed") for f in FSKY]
    out += [t(3, "spin2", r) for r in R]
    # sigma_n = 1 hides the spectral tail below 4e-3 of the peak (dynamic-range control)
    out += [t(2, "spin2", "fixed", f, n) for n in ("5", "1") for f in ("1.0", "0.1")]
    out += [t(1, "spectral", "fixed", noise=n) for n in ("0", "5", "10", "15")]
    return out


def cpu():
    out = [t(2, "nnhealpix", r, f) for r in R for f in FSKY]
    out += [t(1, "nnhealpix", r, noise=n) for r in R for n in ("0", "5", "10", "15")]
    out += [t(3, "nnhealpix", r) for r in R]
    out += [t(2, "nnhealpix", "fixed", f, n) for n in ("5", "1") for f in ("1.0", "0.1")]
    return out


def mlp():
    out = [t(2, "mlpcl", r, f) for r in R for f in FSKY] + [t(3, "mlpcl", r) for r in R]
    out += [t(1, "mlpcl", "fixed", noise=n) for n in ("0", "5", "10", "15")]
    out += [t(2, "mlpcl", "fixed", f, n) for n in ("5", "1") for f in ("1.0", "0.1")]
    return out


def names():
    """Names of the runs of the three lists, one block per list."""
    out = []
    for part in (gpu(), cpu(), mlp()):
        runs = [dict(zip(*[iter(q.replace("--", "").split())] * 2)) for block in part for q in block]
        out.append([f"t{a['test']}_{a['arch']}_{a['regime']}_fsky{float(a['f_sky']):g}_noise{a['noise']}_seed{a['seed']}"
                    for a in runs])
    return out


if __name__ == "__main__":
    print("\n".join(line for block in globals()[sys.argv[1]]() for line in block))
