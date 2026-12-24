#!/usr/bin/env python3
"""Learn a parameter of the angular power spectrum from HEALPix maps, in about a minute on a laptop.

Each map is a Gaussian random field whose power spectrum has a peak at a random multipole, between 4
and 12. The network sees the map and estimates the position of the peak. The maps are simulated with
the library too, so the script needs nothing else.

Usage: python examples/spectrum_peak.py [--polarization]
"""

import argparse

import torch

from torch_harmonics_healpix import InverseHealpixSHT, SpectralCNN

NSIDE, LMAX = 8, 17  # degrees 0 to 16


def simulate(peak, spin, synthesis):
    """One map for each value of ``peak``: (n, 1, npix), or (n, 2, npix) with Q and U from E modes only."""
    ell = torch.arange(LMAX)
    amplitude = torch.exp(-((ell - peak[:, None]) ** 2) / 16)  # square root of the spectrum
    amplitude = amplitude * (ell >= spin)
    alm = torch.randn(len(peak), LMAX, LMAX, dtype=torch.complex64).tril()  # <|a_lm|^2> = 1
    alm[..., 0] = alm[..., 0].real * 2**0.5  # the coefficients with m = 0 are real
    alm = alm * amplitude[..., None]
    if spin:
        return synthesis(torch.stack([alm, torch.zeros_like(alm)], 1))
    return synthesis(alm)[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--polarization", action="store_true", help="Q and U maps instead of one scalar map")
    parser.add_argument("--maps", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    torch.manual_seed(0)
    spin = 2 if args.polarization else 0
    synthesis = InverseHealpixSHT(NSIDE, LMAX, spin=spin)

    # observe only the northern half of the sky, plus a little more
    pixel = torch.arange(12 * NSIDE**2)
    mask = pixel < 450
    peak = 4 + 8 * torch.rand(args.maps + 512)
    maps = simulate(peak, spin, synthesis)
    mean, std = peak.mean(), peak.std()
    target = ((peak - mean) / std)[:, None]  # networks learn best numbers of order one

    net = SpectralCNN(NSIDE, n_out=1, spins=(spin,), mask=mask, lmax=LMAX, channels=16, blocks=3)
    print(sum(p.numel() for p in net.parameters()), "weights")
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    batches = args.maps // 64
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.epochs * batches)
    for epoch in range(args.epochs):
        net.train()
        for i in torch.randperm(args.maps)[: batches * 64].split(64):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(net(maps[i]), target[i]).backward()
            optimizer.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            estimate = net(maps[args.maps:])[:, 0] * std + mean
        error = (estimate - peak[args.maps:]).abs().mean()
        print(f"epoch {epoch + 1}: mean error on new maps {error:.2f} multipoles")


if __name__ == "__main__":
    main()
