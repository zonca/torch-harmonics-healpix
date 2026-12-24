"""The networks that the paper compares with the SpectralCNN of torch_harmonics_healpix.

``NNhealpixCNN`` is a re-implementation of the network of KT19 (their Sect. 4.2 and Fig. 5): four
blocks, each a convolution over a pixel and its neighbors with 32 filters, ReLU, and average pooling
over the four children of each pixel (N_side 16, 8, 4, 2, 1; one more block at N_side = 32), then dropout, a layer of 48 neurons, and
the output. As in the released ``nnhealpix.layers.ConvNeighbours``, the neighbors follow
``healpy.get_all_neighbours``, a missing eighth neighbor counts as zero, and there is no bias.

``SpectrumRegression`` sees only the pseudo-spectra of the masked maps.
"""

import healpy as hp
import numpy as np
import torch
import torch.nn as nn

from torch_harmonics_healpix import HealpixSHT


class NeighbourConvPool(nn.Module):
    """3x3-neighborhood convolution + ReLU + average pooling to nside / 2.

    Maps are kept in NESTED ordering so that pooling is a plain reshape.
    """

    neighbours: torch.Tensor

    def __init__(self, nside: int, in_channels: int, out_channels: int):
        super().__init__()
        npix = hp.nside2npix(nside)
        nb = np.vstack([np.arange(npix), hp.get_all_neighbours(nside, np.arange(npix), nest=True)])
        nb[nb < 0] = npix  # index of the zero padding pixel
        self.register_buffer("neighbours", torch.from_numpy(nb.T.astype(np.int64)))
        self.linear = nn.Linear(9 * in_channels, out_channels, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)  # Keras default

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, npix, C_in] -> [batch, npix / 4, C_out]."""
        b, n, c = x.shape
        x = torch.cat([x, x.new_zeros(b, 1, c)], dim=1)
        x = x[:, self.neighbours.reshape(-1)].reshape(b, n, 9 * c)
        x = torch.relu(self.linear(x))
        return x.reshape(b, n // 4, 4, -1).mean(dim=2)


class NNhealpixCNN(nn.Module):
    """KT19 network. Input [batch, C, npix] in RING ordering."""

    ring_of_nest: torch.Tensor

    def __init__(self, nside: int = 16, in_channels: int = 2, out_channels: int = 2,
                 filters: int = 32, dropout: float = 0.0):
        super().__init__()
        npix = hp.nside2npix(nside)
        self.register_buffer("ring_of_nest", torch.from_numpy(
            hp.nest2ring(nside, np.arange(npix)).astype(np.int64)))
        blocks: list[nn.Module] = []
        c = in_channels
        while nside > 1:
            blocks.append(NeighbourConvPool(nside, c, filters))
            c, nside = filters, nside // 2
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(12 * filters, 48), nn.ReLU(),
                                  nn.Linear(48, out_channels))

    def forward(self, healpix_map: torch.Tensor) -> torch.Tensor:
        x = healpix_map[:, :, self.ring_of_nest].transpose(1, 2)
        out: torch.Tensor = self.head(self.blocks(x).flatten(1))
        return out


class SpectrumRegression(nn.Module):
    """Three hidden layers of 256 neurons on the pseudo-spectra of the masked maps.

    The inputs, from ``features``, are the logarithms of the TT, or EE and BB, pseudo-spectra and, for
    polarization, the EB spectrum divided by sqrt(EE BB), for l = 2 to 3 N_side - 1. They are standardized with
    constants computed once, with ``set_normalization``: batch normalization would add noise that limits
    the accuracy, because its constants change from batch to batch.
    """

    mean: torch.Tensor
    std: torch.Tensor
    per_mode: torch.Tensor

    def __init__(self, nside: int, n_out: int, spin: int, width: int = 256):
        super().__init__()
        lmax = 3 * nside
        self.sht = HealpixSHT(nside, lmax, spin=spin)
        ell, m = torch.arange(lmax)[:, None], torch.arange(lmax)
        self.register_buffer("per_mode", (1.0 + (m > 0)) / (2 * ell + 1), persistent=False)
        n = (lmax - 2) * (3 if spin else 1)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))
        sizes = [n, width, width, width]
        hidden = [q for a, b in zip(sizes, sizes[1:]) for q in (nn.Linear(a, b), nn.ReLU())]
        self.net = nn.Sequential(*hidden, nn.Linear(width, n_out))

    def features(self, maps: torch.Tensor) -> torch.Tensor:
        """Inputs of the network for maps [batch, 1 or 2, npix]; no trainable weights are involved."""
        alm = self.sht(maps)
        auto = (alm.abs() ** 2 * self.per_mode).sum(-1)[..., 2:]
        out = [torch.log(auto + 1e-12).flatten(1)]
        if self.sht.spin:
            cross = ((alm[:, 0] * alm[:, 1].conj()).real * self.per_mode).sum(-1)[..., 2:]
            out.append(cross / torch.sqrt(auto[:, 0] * auto[:, 1] + 1e-24))
        return torch.cat(out, 1)

    def set_normalization(self, features: torch.Tensor) -> None:
        self.std.copy_(features.std(0))
        self.mean.copy_(features.mean(0))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net((features - self.mean) / self.std)
        return out
