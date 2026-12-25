#!/usr/bin/env python3
"""Train one network of the paper and store its predictions on the archived test maps.

--protocol says how the network is trained:

  fresh   a new realization of the 10^5 training maps at every epoch, with the same parameters
  long    as fresh, with twice the epochs, to test whether the training is long enough
  stored  10^5 maps, generated once and used at every epoch. They are drawn on the CPU, so that a seed gives the
          same maps on every device, also when a run resumes on another one
  kt19    the protocol of KT19, for NNhealpix only: stored maps, batches of 32, dropout 0.2, learning
          rate from 1e-3, divided by 10 after 5 epochs without improvement, stop after 20

The first three share the settings in ``RECIPE``: the Adam optimizer, a learning rate that rises
to its maximum and then falls to zero (one cycle), and a fixed number of epochs. In all the cases the
loss is the mean squared error, and the weights of the epoch with the smallest validation error are kept.

All the networks see the same masks and test maps, and validation maps with the same parameters. (The random numbers of
PyTorch differ between a CPU and each model of GPU.) Before training, the simulated maps are compared with the archived
ones, and the run stops if they differ.

A run that is interrupted resumes from its last epoch. It writes, in --outdir, NAME.json (settings,
history, errors), NAME_pred.npz (predictions for the test and validation maps), and NAME.pt (weights).
"""

import argparse
import fcntl
import json
import os
import subprocess
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from astropy.io import fits

from benchmark.maps import NSIDE, add_test_noise, peak_range, sky_mask, test2_file
from benchmark.networks import NNhealpixCNN, SpectrumRegression
from torch_harmonics_healpix import InverseHealpixSHT, SpectralCNN

N_TRAIN, N_VAL, VAL_SEED = 100_000, 10_000, 1234
RECIPE = {  # chosen on the validation maps of Test 2
    "spectral": dict(epochs=60, batch=256, lr=2e-3),
    "general": dict(epochs=60, batch=256, lr=2e-3),  # SpectralCNN with one complex weight for each (l, m)
    "nnhealpix": dict(epochs=400, batch=32, lr=1e-3),
    "regression": dict(epochs=60, batch=256, lr=2e-3),
}
KT19 = dict(epochs=150, batch=32, lr=1e-3, patience=5, stop=20)


class Simulator:
    """Training maps and parameters of one test, on a torch device."""

    def __init__(self, test, noise, f_sky, test_sets, device, nside=NSIDE):
        self.test, self.noise, self.device, self.nside = test, noise, device, nside
        lmax = 3 * nside - 1
        self.spin = 0 if test == 1 else 2
        self.mask = torch.from_numpy(sky_mask(f_sky, nside)).float().to(device)
        self.synthesis = InverseHealpixSHT(nside, lmax + 1, spin=self.spin).to(device)
        # independent real numbers in the coefficients: real parts for m >= 0, imaginary parts for m > 0
        l, m, part = np.meshgrid(np.arange(lmax + 1), np.arange(lmax + 1), (0, 1), indexing="ij")
        used = (l >= self.spin) & (m <= l) & (m >= part)
        self.used = torch.from_numpy(used).to(device)
        self.ell = torch.from_numpy(l[used]).to(device)
        self.rms = torch.from_numpy(np.where(m[used] > 0, 0.5**0.5, 1.0)).float().to(device)
        if test == 3:
            with fits.open(os.path.join(test_sets, "test3_tau_grid.fits")) as h:
                self.tau = h["TAU_VALUES"].data.astype(float)
                cl = np.stack([h[k].data.astype(float)[:, :lmax + 1] for k in ("CL_EE", "CL_BB")], 1)
            self.grid = torch.from_numpy(np.sqrt(np.maximum(cl, 0))).float().to(device)

    def parameters(self, n, seed):
        """Parameters drawn from the prior, (n, number of parameters)."""
        rng = np.random.default_rng(seed)
        if self.test == 3:
            return self.tau[rng.integers(0, len(self.tau), size=n)][:, None]
        return rng.uniform(*peak_range(self.nside), size=(n, self.test))

    def maps(self, parameters, generator, pixels=slice(None), chunk=4096):
        """One masked map (n, 1 or 2, npix) for each row of ``parameters``, or only the given pixels of it."""
        # one array from the start: the maps of an epoch fill a good part of the memory of a GPU
        out = torch.empty(len(parameters), 2 if self.spin else 1, len(self.mask[pixels]), device=self.device)
        done = 0
        for p in np.array_split(parameters, max(1, len(parameters) // chunk)):
            if self.test == 3:
                row = np.abs(self.tau[None] - p).argmin(1)
                amplitude = self.grid[torch.from_numpy(row).to(self.device)][..., self.ell]
            else:
                peaks = torch.from_numpy(p).float().to(self.device)[..., None]
                ell = self.ell.float()
                amplitude = torch.sqrt(torch.exp(-((ell - peaks) ** 2) / (50 * (self.nside / NSIDE) ** 2)) + 1e-5)
            g = torch.randn(amplitude.shape, generator=generator, device=self.device)
            alm = g.new_zeros(*amplitude.shape[:2], *self.used.shape)
            alm[..., self.used] = g * amplitude * self.rms
            alm = torch.view_as_complex(alm)
            m = self.synthesis(alm if self.spin else alm[:, 0])
            m = m.reshape(len(p), -1, m.shape[-1])
            if self.noise > 0:
                m = m + self.noise * torch.randn(m.shape, generator=generator, device=self.device)
            out[done:done + len(p)] = (m * self.mask)[..., pixels]
            done += len(p)
        return out


def build(arch, test, mask, n_out, dropout=0.0):
    """Network for the maps of one test."""
    spin, nside = 0 if test == 1 else 2, round((len(mask) / 12) ** 0.5)
    if arch == "nnhealpix":
        return NNhealpixCNN(nside, 2 if spin else 1, n_out, dropout=dropout)
    if arch == "regression":
        return SpectrumRegression(nside, n_out, spin)
    return SpectralCNN(nside, n_out, spins=(spin,), mask=None if mask.all() else mask, isotropic=arch != "general")


def load_test(sim, noise, f_sky, root):
    """Archived test maps, masked, on the device of ``sim``, and their parameters."""
    name, key = {1: (f"test1_cnn_noise{noise:g}.h5", "ell_p"), 2: (test2_file(f_sky, sim.nside), "ell_ep_bp"),
                 3: ("test3_cnn.h5", "tau_spectrum_index")}[sim.test]
    with h5py.File(os.path.join(root, name)) as h:
        maps, par = h["maps"][:].astype(np.float32), h[key][:].astype(float)
        if sim.test == 2 and not np.array_equal(h["mask"][:] > 0, sim.mask.cpu().numpy() > 0):
            raise RuntimeError(f"{name}: the mask is not the one of the simulator")
    if sim.test > 1:
        maps = add_test_noise(maps, noise)
    x = torch.from_numpy(maps.reshape(len(maps), -1, maps.shape[-1])).to(sim.device) * sim.mask
    return x, par.reshape(len(par), -1)[:, :2 if sim.test == 2 else 1]


def archive_deviation(sim, x, parameters, n=8):
    """Largest difference between the archived maps x and simulated ones, in standard errors.

    It compares the mean pseudo-spectra, and EB correlations, with n simulations of the same parameters.
    """
    features = SpectrumRegression(sim.nside, 1, sim.spin).to(sim.device).features
    gen = torch.Generator(sim.device).manual_seed(20261223)
    with torch.no_grad():
        a = features(x).double()
        b = torch.stack([features(sim.maps(parameters, gen)).double() for _ in range(n)])
    z = (a - b.mean(0)).mean(0) / (b.std(0).mean(0) * ((1 + 1 / n) / len(x)) ** 0.5)
    return float(z.abs().max())


def code_version():
    """Commit of this repository, with a + if tracked files are modified."""
    def git(*c):
        return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), *c],
                              capture_output=True, text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("+" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def percent_error(estimate, truth):
    return 100 * np.abs(estimate - truth) / truth


def run_name(a):
    nside = "" if a.nside == NSIDE else f"_nside{a.nside}"
    return f"t{a.test}_{a.arch}_{a.protocol}_fsky{a.f_sky:g}_noise{a.noise:g}{nside}_seed{a.seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--arch", required=True, choices=tuple(RECIPE))
    p.add_argument("--protocol", required=True, choices=("fresh", "long", "stored", "kt19"))
    p.add_argument("--f_sky", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.0, help="rms of the white noise per pixel")
    p.add_argument("--nside", type=int, default=NSIDE, help="resolution, for Test 2")
    p.add_argument("--seed", type=int, default=42, help="initial weights, parameters, and training maps")
    p.add_argument("--test_sets", required=True, help="directory of the archived test sets (Zenodo 25252749)")
    p.add_argument("--outdir", required=True, help="results, checkpoints, and lock files")
    p.add_argument("--epochs", type=int, help="change the number of epochs of the protocol")
    p.add_argument("--n_train", type=int, default=N_TRAIN)
    p.add_argument("--n_val", type=int, default=N_VAL)
    a = p.parse_args()
    kt19 = a.protocol == "kt19"
    if kt19 and a.arch != "nnhealpix":
        p.error("the protocol kt19 is for nnhealpix only")
    if a.nside != NSIDE and (a.test != 2 or kt19):
        p.error("another resolution is only for Test 2, without the protocol kt19")
    s = dict(KT19 if kt19 else RECIPE[a.arch])
    fresh = a.protocol in ("fresh", "long")
    s["epochs"] = a.epochs or s["epochs"] * (2 if a.protocol == "long" else 1)
    version = code_version()  # now: the code may change during a long run

    os.makedirs(a.outdir, exist_ok=True)
    name = run_name(a)
    out, ckpt = os.path.join(a.outdir, name), os.path.join(a.outdir, f"ckpt_{name}.pt")
    if os.path.exists(out + ".json"):
        print("done already:", name)
        return
    lock = open(os.path.join(a.outdir, "lock_" + name), "w")  # one process per run; dies with it
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("running elsewhere:", name)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = Simulator(a.test, a.noise, a.f_sky, a.test_sets, device, a.nside)
    x_test, test_par = load_test(sim, a.noise, a.f_sky, a.test_sets)
    deviation = archive_deviation(sim, x_test, test_par)
    if deviation > 10:
        raise RuntimeError(f"{name}: simulated maps differ from the archived ones by {deviation:.0f} sigma")
    val_par, train_par = sim.parameters(a.n_val, VAL_SEED), sim.parameters(a.n_train, a.seed)
    # a CPU and a GPU draw different random numbers from the same seed: the maps that must not change
    # if a run is resumed on another device, for validation and of the stored protocols, come from the CPU
    cpu = Simulator(a.test, a.noise, a.f_sky, a.test_sets, torch.device("cpu"), a.nside)
    # only the observed pixels stay in the memory of the GPU
    seen = slice(None) if sim.mask.all() else sim.mask.cpu().nonzero()[:, 0]
    x_val = cpu.maps(val_par, torch.Generator("cpu").manual_seed(VAL_SEED), seen).to(device)
    x_test = x_test[..., seen]
    source = sim if fresh else cpu
    gen = torch.Generator(source.device).manual_seed(a.seed)

    # the networks predict parameters of zero mean and unit variance; for KT19 only tau is rescaled
    offset, scale = (0.055, 0.05 / 12**0.5) if a.test == 3 else (0.0, 1.0) if kt19 else (
        12.5 * a.nside / NSIDE, 15 / 12**0.5 * a.nside / NSIDE)
    y = torch.from_numpy((train_par - offset) / scale).float().to(device)

    torch.manual_seed(a.seed)
    net = build(a.arch, a.test, sim.mask.cpu(), test_par.shape[1], dropout=0.2 if kt19 else 0.0).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=s["lr"])
    steps = -(-a.n_train // s["batch"])
    if kt19:
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=s["patience"], factor=0.1)
    else:
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, s["lr"], total_steps=s["epochs"] * steps)

    def whole(x):
        """Maps with all the pixels, from the observed ones."""
        out = x.new_zeros(*x.shape[:-1], len(sim.mask))
        out[..., seen] = x
        return out

    def draw():
        x = source.maps(train_par, gen, seen).to(device)
        return features(x) if a.arch == "regression" else x

    def features(x):
        with torch.no_grad():
            return torch.cat([net.features(whole(q)) for q in x.split(2048)])

    ready = (lambda x: x) if a.arch == "regression" else whole  # from what is in memory to the input of the network

    def predict(x):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(ready(q)) for q in x.split(256)]).cpu().numpy().astype(float) * scale + offset

    x = draw()
    if a.arch == "regression":  # the spectra need no weights: compute them once, not at every step
        x_val, x_test = features(x_val), features(x_test)
        net.set_normalization(x)

    best, best_state, bad, history = np.inf, None, 0, []
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=device, weights_only=False)
        for q, k in ((net, "net"), (optimizer, "optimizer"), (schedule, "schedule")):
            q.load_state_dict(c[k])
        best, best_state, bad, history = c["best"], c["best_state"], c["bad"], c["history"]
        val = float(percent_error(predict(x_val), val_par).mean())
        if abs(val / history[-1][2] - 1) > 1e-3:
            raise RuntimeError(f"{name}: the validation error of the checkpoint is {val:.4f}%, not {history[-1][2]:.4f}%")
        gen.manual_seed(a.seed + 1000 * (len(history) + 1))
        print("resumed at epoch", len(history) + 1, flush=True)
    for epoch in range(len(history) + 1, s["epochs"] + 1):
        if kt19 and bad >= s["stop"]:
            break
        t0, lr = time.time(), optimizer.param_groups[0]["lr"]
        if fresh and epoch > 1:
            del x  # before the next maps need its memory
            x = draw()
        net.train()
        total = torch.zeros((), device=device)
        for j in torch.randperm(a.n_train, device=device).split(s["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(ready(x[j])), y[j])
            loss.backward()
            optimizer.step()
            if not kt19:
                schedule.step()
            total += loss.detach() * len(j)
        val = float(percent_error(predict(x_val), val_par).mean())
        if not np.isfinite(val):
            raise RuntimeError(f"{name}: the training diverged at epoch {epoch}")
        if kt19:
            schedule.step(val)
        bad += 1
        if val < best:
            best, bad = val, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        history.append([epoch, float(total) / a.n_train, val, lr])
        print(f"{epoch:4d} train {history[-1][1]:.5f} val {val:.3f}% lr {lr:.0e} ({time.time() - t0:.1f}s)", flush=True)
        torch.save(dict(net=net.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        best=best, best_state=best_state, bad=bad, history=history), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    net.load_state_dict(best_state)
    test_pred, val_pred = predict(x_test), predict(x_val)
    np.savez_compressed(out + "_pred.npz", test_pred=test_pred, test_true=test_par, val_pred=val_pred, val_true=val_par)
    torch.save({k: t.cpu() for k, t in best_state.items()}, out + ".pt")
    result = dict({k: v for k, v in vars(a).items() if k not in ("test_sets", "outdir")}, **s,
                  test_error=percent_error(test_pred, test_par).mean(0).tolist(), val_error=best,
                  weights=sum(q.numel() for q in net.parameters()), history=history,
                  maps_seen=a.n_train * (len(history) if fresh else 1),
                  archive_deviation=deviation, code_version=version, torch_version=torch.__version__, device=device.type)
    with open(out + ".json.tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out + ".json.tmp", out + ".json")  # last, and complete: it marks the run as done
    os.remove(ckpt)
    print("TEST", name, np.round(result["test_error"], 3), flush=True)


if __name__ == "__main__":
    main()
