#!/usr/bin/env python3
"""Per-map predictions of the released v4b networks on the archived test sets.

The v4b training scripts stored only the mean errors.  This re-evaluates the
saved weights so that biases, error distributions, and paired comparisons can
be computed, and checks each mean against the published JSON.
"""

import argparse
import glob
import json
import os
import re

import h5py
import numpy as np
import torch

from torch_harmonics_healpix.models.multires_spectral_cnn import MultiResSpectralCNN
from torch_harmonics_healpix.models.spectral_cnn import SpectralCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--test_sets", required=True)
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.weights, "test*_v4b_*seed*.pt"))):
        name = os.path.basename(f)[:-3]
        m = re.match(r"test(\d)_v4b_(?:noise(\d+)_|fsky([\d.]+)_)?seed(\d+)", name)
        test, noise, fsky, seed = int(m[1]), m[2] or "0", m[3] or "1.0", m[4]
        out = f"{a.outdir}/t{test}_spectral_v4b_fsky{float(fsky):g}_noise{noise}_seed{seed}"
        if os.path.exists(out + "_pred.npz"):
            continue
        if test == 1:
            net = MultiResSpectralCNN(nside=16, hidden_channels=32, num_blocks=4, in_channels=1, out_channels=1)
            src, key = f"test1_cnn_noise{noise}.h5", "ell_p"
        else:
            net = SpectralCNN(in_channels=3, out_channels=2 if test == 2 else 1, nside=16, hidden_channels=32,
                              num_blocks=4, inpaint=float(fsky) < 1)
            src, key = (f"test2_cnn_fsky{fsky}.h5", "ell_ep_bp") if test == 2 else ("test3_cnn.h5", "tau_spectrum_index")
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        net.eval()
        with h5py.File(os.path.join(a.test_sets, src)) as h:
            x, y = h["maps"][:].astype(np.float32), h[key][:].astype(float)
            if test > 1:
                mk = h["mask"][:]
                x = np.concatenate([x * mk, np.broadcast_to(mk, (len(x), 1, mk.size))], 1).astype(np.float32)
        y = y[:, :1] if test == 3 else y.reshape(len(x), -1)
        with torch.no_grad():
            pr = torch.cat([net(torch.from_numpy(x[i:i + 100])) for i in range(0, len(x), 100)])
        pr = pr.numpy().reshape(y.shape)
        e = 100 * np.abs(pr - y) / y
        with open(f[:-3] + ".json") as h:
            j = json.load(h)
        pub = [j[k] for k in ("ep_pct_error", "bp_pct_error", "tau_pct_error", "cnn_pct_error", "pct_error") if k in j]
        print(name, "recomputed", np.round(e.mean(0), 3), "published", np.round(pub, 3), flush=True)
        np.savez_compressed(out + "_pred.npz", test_pred=pr, test_true=y)


if __name__ == "__main__":
    main()
