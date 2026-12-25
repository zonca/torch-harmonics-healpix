#!/usr/bin/env python3
"""List the trainings of the paper, one line of arguments of train.py each.

Usage: python paper/run_list.py {gpu,cpu,nside32,names}

  gpu    the SpectralCNN, and the same with filters that are not isotropic
  cpu    the spectrum regression and NNhealpix
  nside32  the three networks at N_side = 32
  names  the names of all the runs, as train.py calls their files
"""

import sys

SEEDS = (42, 123, 777)
F_SKY = ("1.0", "0.5", "0.2", "0.1", "0.05")
TEST1 = [(1, "1.0", noise) for noise in (0, 5, 10, 15)]
TEST2 = [(2, f_sky, 0) for f_sky in F_SKY]
TEST2_NOISE = [(2, f_sky, noise) for noise in (5, 1) for f_sky in ("1.0", "0.1")]
TEST3 = [(3, "1.0", 0)]
TEST3_NOISE = [(3, "0.5", 0.2)]  # with a mask and noise, as for a real measurement

# (test, f_sky, noise) of the runs of each protocol
FRESH = TEST2 + TEST2_NOISE + TEST3 + TEST3_NOISE + TEST1
STORED = TEST2 + TEST2_NOISE[:2]
KT19 = TEST1 + TEST2 + TEST3
GENERAL = LONG = [(2, "1.0", 0), (2, "0.1", 0)]


def nside32():
    case = [(2, "0.1", 0)]
    out = [q for a in ("spectral", "nnhealpix", "regression") for q in lines(a, "fresh", case)]
    out += lines("spectral", "long", case, SEEDS[:1]) + lines("nnhealpix", "long", case) + lines("regression", "long", case)
    return [f"{q} --nside 32" for q in out]


def lines(arch, protocol, configurations, seeds=SEEDS):
    return [f"--test {test} --arch {arch} --protocol {protocol} --f_sky {f_sky} --noise {noise} --seed {seed}"
            for test, f_sky, noise in configurations for seed in seeds]


def gpu():
    return (lines("spectral", "fresh", FRESH) + lines("spectral", "stored", STORED) + lines("general", "fresh", GENERAL)
            + lines("spectral", "long", LONG, SEEDS[:1]))


def cpu():
    out = lines("nnhealpix", "kt19", KT19)
    for arch in ("nnhealpix", "regression"):  # xargs starts them in this order: the longest first
        out = lines(arch, "long", LONG, SEEDS[:1]) + out + lines(arch, "fresh", FRESH) + lines(arch, "stored", STORED)
    return out


def names():
    out = []
    for q in gpu() + cpu() + nside32():
        _, test, _, arch, _, protocol, _, f_sky, _, noise, _, seed, *nside = q.split()
        out.append(f"t{test}_{arch}_{protocol}_fsky{float(f_sky):g}_noise{noise}{'_nside32' if nside else ''}_seed{seed}")
    return out


if __name__ == "__main__":
    print("\n".join({"gpu": gpu, "cpu": cpu, "nside32": nside32, "names": names}[sys.argv[1]]()))
