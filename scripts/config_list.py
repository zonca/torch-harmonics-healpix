#!/usr/bin/env python3
"""Print the control-campaign configurations, one train_controls.py argument line each.

Usage: python scripts/config_list.py {gpu,cpu,mlp}

  gpu   SpectralCNN and its spin-2 variant
  cpu   NNhealpix re-implementation
  mlp   regression on the pseudo-spectra

SpectralCNN on fresh maps is the released v4b campaign and is not repeated, except
at f_sky = 0.1, where it checks train_controls.py against that campaign.
"""
import sys

FSKY, SEEDS = ("1.0", "0.5", "0.2", "0.1", "0.05"), (42, 123, 777)
R = ("fixed", "fresh")


def t(test, arch, regime, fsky="1.0", noise="0"):
    """Argument lines of one configuration, one per seed."""
    return [f"--test {test} --arch {arch} --regime {regime} --f_sky {fsky} --noise {noise} --seed {s}"
            for s in SEEDS]


def gpu():
    out = [t(2, "spectral", "fixed", f) for f in FSKY]
    out += [t(2, "spin2", r, f) for r in ("fresh", "fixed") for f in FSKY]
    out += [t(3, a, r) for a in ("spectral", "spin2") for r in R]
    out += [t(2, a, "fixed", f, "5") for a in ("spectral", "spin2") for f in ("1.0", "0.1")]
    out += [t(1, "spectral", "fixed", noise=n) for n in ("0", "5", "10", "15")]
    # sigma_n = 1 hides the spectral tail below 4e-3 of the peak (dynamic-range control)
    out += [t(2, a, "fixed", f, "1") for a in ("spectral", "spin2") for f in ("1.0", "0.1")]
    # same configuration as the released v4b weights: checks this script against that campaign
    out += [t(2, "spectral", "fresh", "0.1")]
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


if __name__ == "__main__":
    print("\n".join(line for block in globals()[sys.argv[1]]() for line in block))
