"""Convolutional network in harmonic space for HEALPix maps, built on the torch-harmonics transforms."""

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch_harmonics import InverseRealSHT, QuadratureS2, RealSHT

from .sht import HealpixSHT


def grid_shape(lmax: int) -> tuple[int, int]:
    """Latitudes (Gauss-Legendre nodes) and longitudes of the grid used for degrees below ``lmax``.

    It is 4/3 of the smallest grid for these degrees, which limits the aliasing of the nonlinear functions
    applied between two convolutions.
    """
    nlat = 4 * lmax // 3
    return nlat, 2 * nlat


class SpectralConv(nn.Module):
    """Convolution of maps on a latitude-longitude grid with learned filters, in harmonic space.

    Each output channel is a sum of the input channels, with every harmonic coefficient multiplied by
    a weight. An isotropic filter has one real weight for each degree l, like a beam, and commutes
    with all the rotations of the sphere. (The weights of ``torch_harmonics.SpectralConvS2`` are complex, which
    breaks this symmetry.) Otherwise there is one complex weight for each (l, m), and the layer
    commutes only with rotations about the poles; the weights with m > l are stored but have no effect.

    Shape:
        ``(batch, in_channels, nlat, nlon)`` to ``(batch, out_channels, nlat, nlon)``, with
        ``nlat, nlon = grid_shape(lmax)``.
    """

    def __init__(self, in_channels: int, out_channels: int, lmax: int, isotropic: bool = True):
        super().__init__()
        self.sht = RealSHT(*grid_shape(lmax), lmax=lmax, mmax=lmax, grid="legendre-gauss")
        self.isht = InverseRealSHT(*grid_shape(lmax), lmax=lmax, mmax=lmax, grid="legendre-gauss")
        self.isotropic = isotropic
        # (out, in, l), or (out, in, l, m, real and imaginary part)
        shape = (out_channels, in_channels, lmax) + (() if isotropic else (lmax, 2))
        # small, so that the random part of the filters is soon negligible next to what they learn;
        # the normalization that follows the convolution sets the scale of the output
        self.weight = nn.Parameter(torch.randn(shape) / (in_channels * lmax))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alm = self.sht(x)
        if self.isotropic:
            alm = torch.view_as_complex(torch.einsum("bilmc,oil->bolmc", torch.view_as_real(alm), self.weight).contiguous())
        else:
            alm = torch.einsum("bilm,oilm->bolm", alm, torch.view_as_complex(self.weight))
        out: torch.Tensor = self.isht(alm)
        return out


class SpectralCNN(nn.Module):
    """Parameters from HEALPix maps, with convolutions in harmonic space.

    The maps are projected on the spherical harmonics of their spin, which uses every observed
    pixel, and go through ``blocks`` layers of ``SpectralConv``, batch normalization, and ReLU. The
    averages of the last channels over the sphere are the input of a small fully connected network.
    With isotropic filters and no mask the output does not change if the sky is rotated.

    Args:
        nside: resolution of the maps, in RING ordering.
        n_out: number of parameters to estimate.
        spins: the fields in the maps: 0 for a scalar map, 2 for a pair of Q and U maps. For
            example ``(0,)`` for one temperature map, ``(2,)`` for polarization, ``(0, 2)`` for T, Q, U.
        mask: observed pixels, shape ``(npix,)``, or None for the full sky. Pixels where it is zero
            are set to zero, and the mask is given to the network as one more channel. The network
            is trained for this mask.
        lmax: number of degrees used, from 0 to ``lmax - 1``. The default is ``3 * nside``.
        channels: number of channels of each convolution.
        blocks: number of convolutions.
        isotropic: see ``SpectralConv``.

    Shape:
        ``(batch, maps, npix)`` to ``(batch, n_out)``, with one map for each spin 0 and two for each spin 2.
    """

    mask: torch.Tensor
    mask_grid: torch.Tensor

    def __init__(self, nside: int, n_out: int, spins: Sequence[int] = (0,), mask: torch.Tensor | None = None,
                 lmax: int | None = None, channels: int = 32, blocks: int = 4, isotropic: bool = True):
        super().__init__()
        lmax = 3 * nside if lmax is None else lmax
        self.spins = tuple(spins)
        self.maps = [1 if s == 0 else 2 for s in self.spins]
        self.analysis = nn.ModuleDict({str(s): HealpixSHT(nside, lmax, spin=s) for s in sorted(set(self.spins))})
        self.to_grid = InverseRealSHT(*grid_shape(lmax), lmax=lmax, mmax=lmax, grid="legendre-gauss")
        n_in = sum(self.maps)
        full = mask is None
        mask = torch.ones(12 * nside**2) if mask is None else torch.as_tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", mask, persistent=False)
        grid = torch.empty(0) if full else self.to_grid(HealpixSHT(nside, lmax)(mask))[None, None]
        self.register_buffer("mask_grid", grid, persistent=False)
        sizes = [n_in if full else n_in + 1] + [channels] * blocks
        layers = [SpectralConv(a, b, lmax, isotropic) for a, b in zip(sizes, sizes[1:])]
        for layer in layers:  # the same transforms for all: their tables take most of the memory of the network
            layer.sht, layer.isht = layers[0].sht, self.to_grid
        self.blocks = nn.ModuleList(nn.Sequential(layer, nn.BatchNorm2d(channels), nn.ReLU()) for layer in layers)
        self.average = QuadratureS2(grid_shape(lmax), grid="legendre-gauss", normalize=True)
        self.head = nn.Sequential(nn.Linear(channels, 64), nn.ReLU(), nn.Linear(64, n_out))

    def input_maps(self, maps: torch.Tensor) -> torch.Tensor:
        """Band-limited T, E, and B maps on the grid: what the first convolution receives."""
        fields = (maps * self.mask).split(self.maps, 1)
        alm = [self.analysis[str(spin)](x) for spin, x in zip(self.spins, fields)]
        out: torch.Tensor = self.to_grid(torch.cat(alm, 1))
        return out

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        x = self.input_maps(maps)
        if self.mask_grid.numel():
            x = torch.cat([x, self.mask_grid.expand(len(x), -1, -1, -1)], 1)
        for block in self.blocks:
            x = block(x)
        out: torch.Tensor = self.head(self.average(x))
        return out
