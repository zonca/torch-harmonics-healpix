"""SpectralConv and SpectralCNN: symmetries, masks, and learning."""

import healpy as hp
import numpy as np
import pytest
import torch

from torch_harmonics_healpix import SpectralCNN, SpectralConv


def skies(n, lmax, seed=0, spin=2):
    """n random skies of degree up to lmax with a red or blue spectrum, and the same ones rotated at random."""
    rng, ell, out = np.random.default_rng(seed), np.arange(lmax + 1), ([], [])
    np.random.seed(seed)
    for i in range(n):
        cl = np.exp(-((ell - rng.uniform(4, lmax - 4)) ** 2) / 20) * (ell > 1)
        alm = [hp.synalm(cl, lmax=lmax) for _ in range(2)]
        turned = [a.copy() for a in alm]
        angles = rng.uniform(0, 3, 3)
        for a in turned:
            hp.rotate_alm(a, *angles)
        for q, a in zip(out, (alm, turned)):
            q.append(np.array(hp.alm2map_spin(a, 8, 2, lmax)) if spin else hp.alm2map(a[0], 8, lmax=lmax)[None])
    return tuple(torch.tensor(np.array(q), dtype=torch.float32) for q in out)


def set_normalization(net, x):
    """Constants of the batch normalization from the maps x, then evaluation mode."""
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 1.0
    with torch.no_grad():
        net.train()(x)
    return net.eval()


def test_isotropic_convolution_multiplies_each_degree_by_one_number():
    lmax, conv = 9, SpectralConv(2, 3, 9)
    assert conv.weight.shape == (3, 2, 9)
    x = conv.isht(torch.randn(1, 2, lmax, lmax, dtype=torch.complex64).tril())
    a, b = conv.sht(x), conv.sht(conv(x))
    assert torch.allclose(b, torch.einsum("bilm,oil->bolm", a, conv.weight.to(a.dtype)), atol=1e-4)


def test_general_convolution_has_one_weight_per_order():
    lmax, conv = 5, SpectralConv(2, 3, 5, isotropic=False)
    assert conv.weight.shape == (3, 2, 5, 5, 2)
    x = conv.isht(torch.randn(1, 2, lmax, lmax, dtype=torch.complex64).tril())
    a, b = conv.sht(x), conv.sht(conv(x))
    want = torch.einsum("bilm,oilm->bolm", a, torch.view_as_complex(conv.weight))
    want[..., 0] = want[..., 0].real.to(want.dtype)  # a real map has real coefficients at m = 0
    assert torch.allclose(b, want, atol=1e-4)


@pytest.mark.parametrize("spin", [0, 2])
def test_rotating_the_sky_does_not_change_the_output(spin):
    torch.manual_seed(0)
    a, b = skies(24, 16, spin=spin)
    net = set_normalization(SpectralCNN(8, 32, spins=(spin,), channels=16), a)
    with torch.no_grad():
        a, b = net(a), net(b)
    assert (a - b).var(0).sum() < 0.1**2 * a.var(0).sum()  # not zero because of the pixels and of the ReLU


def test_rotation_about_the_poles_is_a_symmetry_of_general_filters():
    torch.manual_seed(0)
    theta, phi = hp.pix2ang(8, np.arange(768))
    x, turn = skies(4, 16)[0], hp.ang2pix(8, theta, phi + np.pi / 2)
    net = set_normalization(SpectralCNN(8, 1, spins=(2,), channels=8, isotropic=False), x)
    with torch.no_grad():
        a, b = net(x), net(x[..., turn])
    assert torch.allclose(a, b, atol=1e-3 * float(a.std()))


def test_input_maps_are_the_band_limited_fields():
    """T, E, and B at the grid nodes, against sums of spherical harmonics from scipy."""
    from scipy.special import sph_harm_y
    lmax, rng = 24, np.random.default_rng(1)
    ell, m = hp.Alm.getlm(lmax - 1)
    alm = (rng.standard_normal((3, len(ell))) + 1j * rng.standard_normal((3, len(ell))) * (m > 0)) * (ell >= 2) * (ell < 9)
    tqu = np.array([hp.alm2map(alm[0], 8, lmax=lmax - 1), *hp.alm2map_spin(alm[1:], 8, 2, lmax - 1)])
    maps = SpectralCNN(8, 1, spins=(0, 2)).input_maps(torch.tensor(tqu[None], dtype=torch.float32))[0].numpy()
    nlat, nlon = 32, 64
    theta = np.arccos(np.polynomial.legendre.leggauss(nlat)[0][::-1])  # from north to south
    assert maps.shape == (3, nlat, nlon)
    for i, j in ((0, 0), (5, 9), (17, 30), (28, 63)):
        y = sph_harm_y(ell, m, theta[i], 2 * np.pi * j / nlon)
        assert np.allclose(maps[:, i, j], (np.where(m == 0, 1, 2) * (alm * y).real).sum(1), atol=0.03 * np.abs(maps).max())


def test_masked_pixels_are_ignored():
    torch.manual_seed(0)
    mask = torch.arange(768) < 200
    x = torch.randn(3, 2, 768)
    net = set_normalization(SpectralCNN(8, 2, spins=(2,), mask=mask, channels=8), x)
    with torch.no_grad():
        assert torch.equal(net(x), net(torch.where(mask, x, 1e3)))
        assert not torch.equal(net(x), net(torch.where(mask, 1.1 * x, x)))
    assert net.blocks[0][0].weight.shape[1] == 3  # Q and U give E and B; the third channel is the mask


def test_every_observed_pixel_has_the_same_influence():
    """No pixel is skipped or counted twice when the maps are moved to the grid."""
    net, noise = SpectralCNN(8, 1, spins=(0,)), torch.randn(500, 1, 32, 64)
    x = torch.zeros(500, 1, 768, requires_grad=True)
    area = net.average(torch.eye(32)[:, None, :, None].expand(-1, 1, -1, 64))[:, 0]  # of each latitude
    weight = torch.autograd.grad((net.input_maps(x) * noise * area[:, None] ** 0.5).sum(), x)[0].square().mean((0, 1))
    assert weight.min() > 0.6 * weight.mean() and weight.max() < 1.6 * weight.mean()


def test_network_learns_the_peak_of_a_spectrum():
    """A small network on 512 maps, much better than the best constant answer."""
    torch.manual_seed(0)
    rng, ell = np.random.default_rng(0), np.arange(12)
    peak = rng.uniform(2, 8, 640)
    np.random.seed(0)
    x = torch.tensor(np.array([hp.synfast(np.exp(-((ell - p) ** 2) / 4), 4, lmax=11) for p in peak]), dtype=torch.float32)[:, None]
    y = torch.tensor((peak - 5) / 1.73, dtype=torch.float32)[:, None]
    net = SpectralCNN(4, 1, channels=16, blocks=2)
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(12):
        for j in torch.randperm(512).split(64):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(net(x[j]), y[j]).backward()
            optimizer.step()
    with torch.no_grad():
        assert torch.nn.functional.mse_loss(net.eval()(x[512:]), y[512:]) < 0.15


def test_layers_share_the_tables_of_the_transforms():
    net = SpectralCNN(nside=8, n_out=1, blocks=3)
    assert len({id(b[0].sht) for b in net.blocks}) == 1 and all(b[0].isht is net.to_grid for b in net.blocks)
