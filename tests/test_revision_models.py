"""Harmonic basis, KT19 re-implementation, and spin-2 front end."""

import healpy as hp
import numpy as np
import torch

from torch_harmonics_healpix.harmonic_basis import scalar_basis, spin2_basis
from torch_harmonics_healpix.models.nnhealpix import NNhealpixCNN
from torch_harmonics_healpix.models.spin2_spectral_cnn import Spin2SpectralCNN


def test_scalar_basis_addition_theorem():
    ell, Y = scalar_basis(8, 12)
    for q in (0, 3, 12):
        p = (Y[:, ell == q] ** 2).sum(1)
        assert np.allclose(p, (2 * q + 1) / (4 * np.pi))


def test_spin2_basis_matches_healpy_eb():
    ell, YE, YB = spin2_basis(8, 10)
    rng = np.random.default_rng(0)
    d = YE @ rng.standard_normal(ell.size)
    cl = hp.anafast([np.zeros(768), d[:768], d[768:]], lmax=10, pol=True, iter=10)
    assert cl[2].max() < 1e-6 * cl[1].max()
    p = (YB ** 2).sum()  # Q^2 + U^2 per mode integrates to one
    assert np.isclose(p * hp.nside2pixarea(8), ell.size, rtol=1e-2)


def test_nnhealpix_matches_kt19_layout():
    net = NNhealpixCNN(16, in_channels=2, out_channels=2)
    assert sum(q.numel() for q in net.parameters()) == 46802
    assert net(torch.randn(3, 2, 3072)).shape == (3, 2)
    nb = net.blocks[0].neighbours
    assert int((nb == 3072).any(1).sum()) == 24  # KT19: 24 pixels have 7 neighbors


def test_nnhealpix_first_layer_is_a_neighbour_stencil():
    net = NNhealpixCNN(16, in_channels=1, out_channels=1)
    conv = net.blocks[0]
    x = torch.zeros(1, 3072, 1)
    x[0, 1000, 0] = 1.0
    touched = torch.where(conv(x).abs().sum(-1)[0] > 0)[0].numpy()
    near = np.unique(np.r_[1000, hp.get_all_neighbours(16, 1000, nest=True)] // 4)
    assert set(touched) <= set(near)


def test_spin2_front_end_separates_e_and_b():
    net = Spin2SpectralCNN(np.ones(3072), hidden_channels=2, num_blocks=1)
    ell, YE, _ = spin2_basis(16, 25)
    d = YE @ np.random.default_rng(1).standard_normal(ell.size)
    eb = net.eb_maps(torch.tensor(d[None], dtype=torch.float32))[0]
    assert eb[1].std() < 0.03 * eb[0].std()
