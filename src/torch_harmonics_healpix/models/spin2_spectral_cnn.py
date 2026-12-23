"""SpectralCNN with an exact spin-2 (E/B) front end on a consistent grid.

Two changes with respect to :class:`SpectralCNN`; the convolution blocks,
pooling, and regression head are the same.

1. The masked Q/U map is analyzed on the HEALPix pixels with the spin-2
   harmonics, a_lm = (4 pi / N_pix) sum_p W_p Y_lm(p) d_p, giving pseudo-E and
   pseudo-B coefficients.  No information is thrown away by nearest-neighbor
   resampling and E and B enter as separate scalar channels.
2. E, B, and the mask are synthesized at the actual nodes of the
   torch-harmonics grid with n_lat = 2 (l_max + 1), for which the Clenshaw-Curtis
   quadrature of the later blocks is alias-free over the retained modes.
"""

import healpy as hp
import numpy as np
import torch
import torch.nn as nn
from torch_harmonics import InverseRealSHT, RealSHT

from ..harmonic_basis import scalar_basis, spin2_basis
from .spectral_cnn import SpectralConvBlock


class Spin2SpectralCNN(nn.Module):
    """Input [batch, 2, npix] masked Q/U (RING); output [batch, out_channels]."""

    analysis: torch.Tensor
    mask_grid: torch.Tensor
    re_l: torch.Tensor
    re_m: torch.Tensor
    re_k: torch.Tensor
    im_l: torch.Tensor
    im_m: torch.Tensor
    im_k: torch.Tensor
    re_f: torch.Tensor

    def __init__(self, mask: np.ndarray, nside: int = 16, out_channels: int = 2,
                 hidden_channels: int = 32, num_blocks: int = 4, n_modes: int = 33):
        super().__init__()
        lmax = n_modes - 1
        nlat, nlon = 2 * n_modes, 4 * n_modes
        self.n_modes = n_modes
        self.sht = RealSHT(nlat, nlon, lmax=n_modes, mmax=n_modes, grid="equiangular")
        self.isht = InverseRealSHT(nlat, nlon, lmax=n_modes, mmax=n_modes, grid="equiangular")
        area = hp.nside2pixarea(nside)
        ell, YE, YB = spin2_basis(nside, lmax)
        # rows: (E, B) x real modes; columns: stacked Q, U pixels
        A = area * np.stack([YE.T, YB.T])
        self.register_buffer("analysis", torch.from_numpy(A.astype(np.float32)))
        # position of each real mode in the (l, m) complex coefficient array
        re_l, re_m, im_l, im_m, re_k, im_k = [], [], [], [], [], []
        k = 0
        for el in range(2, lmax + 1):
            re_l.append(el); re_m.append(0); re_k.append(k); k += 1
            for m in range(1, el + 1):
                re_l.append(el); re_m.append(m); re_k.append(k); k += 1
                im_l.append(el); im_m.append(m); im_k.append(k); k += 1
        for name, val in dict(re_l=re_l, re_m=re_m, re_k=re_k,
                              im_l=im_l, im_m=im_m, im_k=im_k).items():
            self.register_buffer(name, torch.tensor(val))
        # real modes are a_lm = g for m = 0 and g / sqrt(2) for each part, m > 0
        self.register_buffer("re_f", torch.tensor([1.0 if m == 0 else 2**-0.5 for m in re_m]))
        # band-limited mask map at the grid nodes (constant channel)
        lt, YT = scalar_basis(nside, lmax)
        m_alm = area * YT.T @ mask.astype(float)
        theta = np.linspace(0, np.pi, nlat)
        phi = np.arange(nlon) * 2 * np.pi / nlon
        near = hp.ang2pix(nside, *(a.ravel() for a in np.meshgrid(theta, phi, indexing="ij")))
        self.register_buffer("mask_grid", torch.from_numpy(
            (YT @ m_alm)[near].reshape(1, 1, nlat, nlon).astype(np.float32)))
        self.blocks, self.norms = nn.ModuleList(), nn.ModuleList()
        c = 3
        for _ in range(num_blocks):
            self.blocks.append(SpectralConvBlock(self.sht, self.isht, c, hidden_channels))
            self.norms.append(nn.BatchNorm2d(hidden_channels))
            c = hidden_channels
        self.fc = nn.Sequential(nn.Linear(hidden_channels, 64), nn.ReLU(), nn.Dropout(0.2),
                                nn.Linear(64, out_channels))

    def eb_maps(self, qu: torch.Tensor) -> torch.Tensor:
        """Pseudo-E and pseudo-B scalar maps on the equiangular grid."""
        b = qu.shape[0]
        g = torch.einsum("ekp,bp->bek", self.analysis, qu.reshape(b, -1))
        re = g.new_zeros(b, 2, self.n_modes, self.n_modes)
        im = torch.zeros_like(re)
        re[:, :, self.re_l, self.re_m] = g[:, :, self.re_k] * self.re_f
        im[:, :, self.im_l, self.im_m] = g[:, :, self.im_k] * 2**-0.5
        out: torch.Tensor = self.isht(torch.complex(re, im))
        return out

    def forward(self, qu: torch.Tensor) -> torch.Tensor:
        x = self.eb_maps(qu)
        x = torch.cat([x, self.mask_grid.expand(x.shape[0], -1, -1, -1)], dim=1)
        for i, (block, norm) in enumerate(zip(self.blocks, self.norms)):
            x = norm(block(x))
            if i < len(self.blocks) - 1:
                x = torch.relu(x)
        out: torch.Tensor = self.fc(x.mean(dim=(-2, -1)))
        return out
