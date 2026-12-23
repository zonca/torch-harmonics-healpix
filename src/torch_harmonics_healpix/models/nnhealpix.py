"""PyTorch re-implementation of the NNhealpix network of Krachmalnicoff & Tomasi (2019).

Architecture (their Sect. 4.2 and Fig. 5): four building blocks, each a
convolution over a pixel and its eight neighbors with 32 filters, ReLU, and
average pooling over the four nested children (N_side 16 -> 8 -> 4 -> 2 -> 1),
then flatten, Dropout(0.2), a 48-neuron ReLU layer, and the linear output.
Neighbor order follows ``healpy.get_all_neighbours``; a missing eighth neighbor
contributes zero.  Convolutions carry no bias, the default of the released
``nnhealpix.layers.ConvNeighbours``.
"""

import healpy as hp
import numpy as np
import torch
import torch.nn as nn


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
                 filters: int = 32):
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
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(12 * filters, 48), nn.ReLU(),
                                  nn.Linear(48, out_channels))

    def forward(self, healpix_map: torch.Tensor) -> torch.Tensor:
        x = healpix_map[:, :, self.ring_of_nest].transpose(1, 2)
        out: torch.Tensor = self.head(self.blocks(x).flatten(1))
        return out
