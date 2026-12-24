"""Harmonic basis, KT19 re-implementation, and spin-2 front end."""

import healpy as hp
import numpy as np
import pytest
import torch

from torch_harmonics_healpix.harmonic_basis import scalar_basis, spin2_basis
from torch_harmonics_healpix.models.nnhealpix import NNhealpixCNN
from torch_harmonics_healpix.models.harmonic_spectral_cnn import HarmonicSpectralCNN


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
    net = HarmonicSpectralCNN(np.ones(3072), hidden_channels=2, num_blocks=1)
    ell, YE, _ = spin2_basis(16, 25)
    d = YE @ np.random.default_rng(1).standard_normal(ell.size)
    eb = net.input_maps(torch.tensor(d[None], dtype=torch.float32))[0]
    assert eb[1].std() < 0.03 * eb[0].std()


def test_nnhealpix_block_averages_the_children_of_each_pixel():
    """With a filter that only copies the pixel, one block must be healpy's own degrading of the RING map."""
    net = NNhealpixCNN(16, in_channels=2, out_channels=2)
    with torch.no_grad():
        net.blocks[0].linear.weight.zero_()
        net.blocks[0].linear.weight[0, 1] = 1.0  # central pixel (first of nine) of the second channel
    x = np.random.default_rng(0).uniform(1, 2, (1, 2, 3072))
    out = {}
    net.blocks[0].register_forward_hook(lambda m, i, o: out.update(block=o))
    net(torch.tensor(x, dtype=torch.float32))
    want = hp.ud_grade(x[0, 1], 8, order_in="RING", order_out="NESTED")
    assert np.allclose(out["block"][0, :, 0].detach().numpy(), want, atol=1e-5)


def test_spin2_front_end_synthesizes_e_and_b_at_the_grid_nodes():
    """Against a sum of spherical harmonics from scipy, amplitude and phase, with a_lm from healpy."""
    from scipy.special import sph_harm_y
    lmax, rng = 32, np.random.default_rng(1)
    alm = np.zeros((2, hp.Alm.getsize(lmax)), complex)
    ell, m = hp.Alm.getlm(lmax)
    for a in alm:
        a[:] = (rng.standard_normal(len(ell)) + 1j * rng.standard_normal(len(ell)) * (m > 0)) * ((ell >= 2) & (ell < 20))
    qu = np.array(hp.alm2map_spin(alm, 16, 2, lmax))
    front = HarmonicSpectralCNN(np.ones(3072))
    maps = front.input_maps(torch.tensor(qu[None], dtype=torch.float32))[0].numpy()
    nlat, nlon = maps.shape[1:]
    for i, j in ((5, 0), (20, 17), (33, 60), (50, 131)):
        y = sph_harm_y(ell, m, np.pi * i / (nlat - 1), 2 * np.pi * j / nlon)
        want = (np.where(m == 0, 1, 2) * (alm * y).real).sum(1)
        assert np.allclose(maps[:, i, j], want, atol=0.03 * np.abs(maps).max())


def test_scalar_input_layer_synthesizes_the_map_at_the_grid_nodes():
    """The spin-0 counterpart: all the multipoles from the monopole up, against scipy."""
    from scipy.special import sph_harm_y
    lmax, rng = 32, np.random.default_rng(2)
    ell, m = hp.Alm.getlm(lmax)
    alm = (rng.standard_normal(len(ell)) + 1j * rng.standard_normal(len(ell)) * (m > 0)) * (ell < 20)
    t = hp.alm2map(alm, 16, lmax=lmax, pixwin=False)
    pseudo = hp.map2alm(t, lmax=lmax, iter=0)  # one pass with equal pixel weights, as in the input layer
    assert np.abs(pseudo - alm).max() < 0.1 * np.abs(alm).max()
    net = HarmonicSpectralCNN(np.ones(3072), out_channels=1, spin=0)
    maps = net.input_maps(torch.tensor(t[None, None], dtype=torch.float32))[0].numpy()
    assert maps.shape == (1, 66, 132)
    for i, j in ((0, 0), (5, 0), (20, 17), (33, 60), (50, 131), (65, 3)):
        y = sph_harm_y(ell, m, np.pi * i / 65, 2 * np.pi * j / 132)
        assert np.isclose(maps[0, i, j], (np.where(m == 0, 1, 2) * (pseudo * y).real).sum(), atol=1e-4 * np.abs(maps).max())
    with pytest.raises(ValueError):
        HarmonicSpectralCNN(np.ones(3072), spin=1)


@pytest.mark.parametrize("spin", [0, 2])
def test_every_observed_pixel_reaches_the_network(spin):
    """The input layer reads all the pixels, with weights that do not single any of them out."""
    net = HarmonicSpectralCNN(np.ones(3072), out_channels=1, spin=spin)
    weight = net.analysis.square().sum((0, 1)).numpy()
    assert weight.shape == (3072 * (1 if spin == 0 else 2),) and weight.min() > 0.8 * weight.max()
