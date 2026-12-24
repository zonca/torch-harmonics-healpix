#!/usr/bin/env python3
"""Controlled re-training of all architectures under one protocol.

The v4b training scripts draw a NEW map realization every time an example is
visited (labels fixed), so a "10^5-map" run lasting 80 epochs sees 8 x 10^6
distinct maps.  KT19 trained on 10^5 stored maps.  ``--regime`` makes this
explicit:

  fixed   10^5 maps generated once and revisited every epoch (KT19 protocol)
  fresh   labels fixed, new realization every epoch (v4b protocol)

Optimizer protocol as KT19: Adam(1e-3), batch 32, MSE, learning rate / 10
after 5 epochs without improvement of the validation error, stop after 20.
All networks see the same masks, validation maps, and archived test maps;
per-map validation and test predictions are stored for paired statistics.
Before training, the simulated maps are compared with the archived test maps
and the run is refused if they differ (``archive_deviation``).

Maps are synthesized as Y sqrt(C_l) g with the dense healpy basis of
``harmonic_basis`` (same distribution as synfast).
"""

import argparse
import fcntl
import functools
import json
import os
import subprocess
import time

import h5py
import numpy as np
import torch
import torch.nn as nn

from torch_harmonics_healpix.data_generation_test2 import add_test_noise, create_sky_mask
from torch_harmonics_healpix.harmonic_basis import scalar_basis, spin2_basis

NSIDE, LMAX, SIGMA_P = 16, 47, 5.0
ARCHS = ("spectral", "nnhealpix", "spin2", "mlpcl")
# minutes to build on a busy node, and needed by the simulator, the check of the maps, and the regression
spin2_basis = functools.lru_cache(maxsize=1)(spin2_basis)


def shared_mask(f_sky):
    """The mask of the v4b campaign and of the archived CNN test sets."""
    return create_sky_mask(f_sky, NSIDE, np.random.default_rng(0)).astype(np.float32)


class Simulator:
    """Labels, spectra, and map synthesis for one test on a torch device."""

    def __init__(self, test, noise, f_sky, tau_grid, device):
        self.test, self.noise, self.device = test, noise, device
        self.mask = torch.from_numpy(shared_mask(f_sky)).to(device)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        if test == 1:
            self.ell, Y = scalar_basis(NSIDE, LMAX)
            self.Y = [to(Y.T)]
        else:
            self.ell, YE, YB = spin2_basis(NSIDE, LMAX)
            self.Y = [to(YE.T), to(YB.T)]
        self.l = torch.from_numpy(self.ell.astype(np.float32)).to(device)
        if test == 3:
            from astropy.io import fits
            with fits.open(tau_grid) as hd:
                self.tau = hd["TAU_VALUES"].data.astype(float)
                # E modes and the faint lensing B modes, both present in the archived test maps
                cl = [hd[x].data.astype(float)[:, :LMAX + 1] for x in ("CL_EE", "CL_BB")]
            self.cl_modes = [to(np.sqrt(np.maximum(c, 0))[:, self.ell]) for c in cl]

    def labels(self, n, rng):
        if self.test == 3:
            idx = rng.integers(0, len(self.tau), size=n)
            return idx, self.tau[idx][:, None]
        lab = rng.uniform(5.0, 20.0, size=(n, self.test))
        return None, lab

    def maps(self, lab, idx, gen):
        """Masked maps [n, C, npix], float32 on device."""
        out = 0
        for k, Y in enumerate(self.Y):
            if self.test == 3:
                amp = self.cl_modes[k][idx]
            else:
                p = lab[:, k:k + 1]
                amp = torch.sqrt(torch.exp(-(self.l[None] - p) ** 2 / (2 * SIGMA_P**2)) + 1e-5)
            g = torch.randn(amp.shape, generator=gen, device=self.device)
            out = out + (amp * g) @ Y
        if self.noise > 0:
            out = out + self.noise * torch.randn(out.shape, generator=gen, device=self.device)
        return out.reshape(len(out), -1, self.mask.numel()) * self.mask


class PseudoClMLP(nn.Module):
    """MLP on the pseudo-spectra of the masked map: no map-level layers.

    Input features are log C~_l of EE and BB (or TT) and the normalized EB
    cross-spectrum, l = 2..47, of the same masked maps the CNNs receive.
    """

    def __init__(self, sim, out_channels, width=256):
        super().__init__()
        self.pol = sim.test != 1
        lmin = 2
        keep = np.where(sim.ell >= lmin)[0]
        if self.pol:
            _, YE, YB = spin2_basis(NSIDE, LMAX)
            A = np.stack([YE.T, YB.T])
        else:
            _, Y = scalar_basis(NSIDE, LMAX)
            A = Y.T[keep][None]
        self.register_buffer("A", torch.from_numpy((4 * np.pi / 3072 * A).astype(np.float32)))
        ell = sim.ell[keep]
        P = np.array([(ell == x) / (2 * x + 1.0) for x in range(lmin, LMAX + 1)])
        self.register_buffer("P", torch.from_numpy(P.T.astype(np.float32)))
        nf = P.shape[0] * (3 if self.pol else 1)
        self.norm = nn.BatchNorm1d(nf)
        self.net = nn.Sequential(nn.Linear(nf, width), nn.ReLU(), nn.Linear(width, width),
                                 nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, out_channels))

    def features(self, x):
        """Spectral features of masked maps; no trainable weights involved."""
        a = torch.einsum("ekp,bp->bek", self.A, x.reshape(len(x), -1))
        cl = (a**2) @ self.P
        f = [torch.log(cl + 1e-12).flatten(1)]
        if self.pol:
            eb = (a[:, 0] * a[:, 1]) @ self.P
            f.append(eb / torch.sqrt(cl[:, 0] * cl[:, 1] + 1e-24))
        return torch.cat(f, 1)

    def forward(self, f):
        return self.net(self.norm(f))


class WithMaskChannel(nn.Module):
    """The v4b SpectralCNN takes (Q, U, mask); append the constant mask."""

    def __init__(self, net, mask):
        super().__init__()
        self.net = net
        self.register_buffer("mask", mask.clone())

    def forward(self, x):
        return self.net(torch.cat([x, self.mask.expand(len(x), 1, -1)], 1))


def build(arch, sim, f_sky, n_out):
    """Network of the paper for this architecture and test; input is the masked maps."""
    if arch == "nnhealpix":
        from torch_harmonics_healpix.models.nnhealpix import NNhealpixCNN
        return NNhealpixCNN(NSIDE, in_channels=1 if sim.test == 1 else 2, out_channels=n_out)
    if arch == "mlpcl":
        return PseudoClMLP(sim, n_out)
    if arch == "spin2":
        from torch_harmonics_healpix.models.spin2_spectral_cnn import Spin2SpectralCNN
        return Spin2SpectralCNN(sim.mask.cpu().numpy(), NSIDE, n_out)
    if sim.test == 1:
        from torch_harmonics_healpix.models.multires_spectral_cnn import MultiResSpectralCNN
        net = MultiResSpectralCNN(nside=NSIDE, hidden_channels=32, num_blocks=4,
                                  in_channels=1, out_channels=1)
        return nn.Sequential(net, nn.Unflatten(0, (-1, 1)))
    from torch_harmonics_healpix.models.spectral_cnn import SpectralCNN
    net = SpectralCNN(in_channels=3, out_channels=n_out, nside=NSIDE, hidden_channels=32,
                      num_blocks=4, inpaint=f_sky < 1.0)
    net = WithMaskChannel(net, sim.mask)
    return nn.Sequential(net, nn.Unflatten(0, (-1, 1))) if n_out == 1 else net


def load_test(sim, test, noise, f_sky, root):
    """Archived test maps (masked, on the device of ``sim``) and their true parameters."""
    if test == 1:
        name, key = f"test1_cnn_noise{noise:g}.h5", "ell_p"
    elif test == 2:
        name, key = f"test2_cnn_fsky{f_sky}.h5", "ell_ep_bp"
    else:
        name, key = "test3_cnn.h5", "tau_spectrum_index"
    with h5py.File(os.path.join(root, name)) as h:
        m, lab = h["maps"][:].astype(np.float32), h[key][:]
        if test > 1:
            assert np.array_equal(h["mask"][:] > 0, sim.mask.cpu().numpy() > 0)
    lab = lab[:, :1] if test == 3 else lab.reshape(len(m), -1)
    if test == 2 and noise > 0:
        m = add_test_noise(m, noise)
    x = torch.from_numpy(m.reshape(len(m), -1, 3072)).to(sim.device) * sim.mask
    return x, lab.astype(float)


def archive_deviation(sim, x, lab, n=8):
    """Largest difference between archived and simulated maps, in standard errors.

    Compares the mean pseudo-spectra (and EB correlations) of the archived test maps x
    with those of n simulations of the same parameters.  Uses its own random numbers.
    """
    net = PseudoClMLP(sim, 1).to(sim.device)
    idx = torch.from_numpy(np.abs(sim.tau[None] - lab).argmin(1)).to(sim.device) if sim.test == 3 else None
    par = torch.from_numpy(lab.astype(np.float32)).to(sim.device)
    gen = torch.Generator(sim.device).manual_seed(20261223)
    with torch.no_grad():
        a = net.features(x).double()
        b = torch.stack([net.features(sim.maps(par, idx, gen)).double() for _ in range(n)])
    z = (a - b.mean(0)).mean(0) / (b.std(0).mean(0) * ((1 + 1 / n) / len(x)) ** 0.5)
    return float(z.abs().max())


def code_version():
    """Commit of this repository, with a + if tracked files are modified."""
    run = lambda *c: subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), *c],
                                    capture_output=True, text=True, check=True).stdout.strip()
    try:
        return run("rev-parse", "HEAD") + ("+" if run("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--arch", required=True, choices=ARCHS)
    p.add_argument("--regime", required=True, choices=("fixed", "fresh"))
    p.add_argument("--f_sky", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.0, help="white noise rms per pixel")
    p.add_argument("--seed", type=int, default=42, help="initialization, labels, and training maps")
    p.add_argument("--n_train", type=int, default=100000)
    p.add_argument("--n_val", type=int, default=10000)
    p.add_argument("--max_epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--test_sets", required=True, help="directory of the archived test sets (Zenodo 25252749)")
    p.add_argument("--outdir", required=True, help="results, checkpoints, and lock files")
    a = p.parse_args()
    version = code_version()  # of the code in memory: read before a long training, not after

    tag = f"t{a.test}_{a.arch}_{a.regime}_fsky{a.f_sky:g}_noise{a.noise:g}_seed{a.seed}"
    out, ckpt = os.path.join(a.outdir, tag + ".json"), os.path.join(a.outdir, "ckpt_" + tag + ".pt")
    os.makedirs(a.outdir, exist_ok=True)
    if os.path.exists(out):
        print("done already:", tag)
        return
    plan = os.path.join(a.outdir, "campaign.txt")  # current list of runs, if there is one
    if os.path.exists(plan):
        with open(plan) as h:
            if tag not in h.read().split():
                print("not in the campaign:", tag)
                return
    # one process per configuration across all jobs; the lock dies with the process
    lock = open(os.path.join(a.outdir, "lock_" + tag), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("running elsewhere:", tag)
        return
    if a.arch == "mlpcl" and os.path.exists(ckpt) and time.time() - os.path.getmtime(ckpt) < 900:
        print("active checkpoint from a job without lock:", tag)
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = Simulator(a.test, a.noise, a.f_sky, os.path.join(a.test_sets, "test3_tau_grid.fits"), dev)
    # targets: raw multipoles as in KT19 and v4b; tau is standardized for every network
    off, scale = (0.055, 0.05 / 12**0.5) if a.test == 3 else (0.0, 1.0)

    def dataset(n, seed, gen):
        idx, lab = sim.labels(n, np.random.default_rng(seed))
        idx = None if idx is None else torch.from_numpy(idx).to(dev)
        lab_t = torch.from_numpy(lab.astype(np.float32)).to(dev)
        def draw(chunk=4096):
            return torch.cat([sim.maps(lab_t[i:i + chunk], None if idx is None else idx[i:i + chunk], gen)
                              for i in range(0, n, chunk)])
        return lab, (lab_t - off) / scale, draw

    gen_v = torch.Generator(dev).manual_seed(1234)
    val_lab, _, draw_v = dataset(a.n_val, 1234, gen_v)
    xv = draw_v()
    xt, test_lab = load_test(sim, a.test, a.noise, a.f_sky, a.test_sets)
    deviation = archive_deviation(sim, xt, test_lab)
    if deviation > 10:
        raise RuntimeError(f"{tag}: simulated maps differ from the archived test maps by {deviation:.0f} sigma")

    torch.manual_seed(a.seed)
    net = build(a.arch, sim, a.f_sky, test_lab.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.1)
    gen_t = torch.Generator(dev).manual_seed(a.seed)
    _, y, draw_t = dataset(a.n_train, a.seed, gen_t)
    if a.arch == "mlpcl":  # the features are fixed functions of the maps: compute them in bulk
        def featurize(z):
            with torch.no_grad():
                return torch.cat([net.features(z[i:i + 2048]) for i in range(0, len(z), 2048)])
        draw_maps, draw_t = draw_t, lambda: featurize(draw_maps())
        xv, xt = featurize(xv), featurize(xt)
    x = draw_t()

    def predict(x):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(x[i:i + 256]) for i in range(0, len(x), 256)]).cpu().numpy() * scale + off

    err = lambda pr, tr: 100 * np.abs(pr - tr) / tr
    best, best_state, bad, start, hist = np.inf, None, 0, 1, []
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        best, best_state, bad, start, hist = c["best"], c["best_state"], c["bad"], c["epoch"] + 1, c["hist"]
        gen_t.manual_seed(a.seed + 1000 * start)
        print("resumed at epoch", start, flush=True)
    for ep in range(start, a.max_epochs + 1):
        if bad >= 20:
            break
        t0, lr = time.time(), opt.param_groups[0]["lr"]
        if a.regime == "fresh" and ep > 1:
            x = draw_t()
        net.train()
        tot, perm = 0.0, torch.randperm(a.n_train, device=dev)
        for i in range(0, a.n_train, a.batch):
            j = perm[i:i + a.batch]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(x[j]), y[j])
            loss.backward()
            opt.step()
            tot += loss.detach()
        v = err(predict(xv), val_lab).mean()
        sched.step(v)
        if v < best:
            best, bad = float(v), 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
        hist.append([ep, float(tot) * a.batch / a.n_train, float(v), lr])
        print(f"{ep:4d} train {hist[-1][1]:.4f} val {v:.3f}% lr {opt.param_groups[0]['lr']:.0e} "
              f"bad {bad} ({time.time() - t0:.1f}s)", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        best=best, best_state=best_state, bad=bad, epoch=ep, hist=hist), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    net.load_state_dict(best_state)
    pt, pv = predict(xt), predict(xv)
    np.savez_compressed(out.replace(".json", "_pred.npz"), test_pred=pt, test_true=test_lab,
                        val_pred=pv, val_true=val_lab)
    # skip the constant harmonic matrices, which are rebuilt by the constructor
    torch.save({k: t.cpu() for k, t in best_state.items() if not k.endswith(("analysis", ".A"))},
               out.replace(".json", ".pt"))
    e = err(pt, test_lab)
    res = dict(vars(a), epochs=len(hist), best_val_pct=best, test_pct=e.mean(0).tolist(),
               test_pct_sem=(e.std(0) / len(e)**0.5).tolist(), test_median_pct=np.median(e, 0).tolist(),
               n_params=sum(q.numel() for q in net.parameters()), history=hist,
               distinct_maps=a.n_train * (len(hist) if a.regime == "fresh" else 1),
               code_version=version, torch_version=torch.__version__, device=dev.type,
               archive_deviation=deviation)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    os.remove(ckpt)
    print("TEST", tag, np.round(e.mean(0), 3), flush=True)


if __name__ == "__main__":
    main()
