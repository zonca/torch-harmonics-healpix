"""The networks and the harmonics of benchmark/, and the facts that the paper quotes about them."""

import healpy as hp
import numpy as np
import pytest
import torch

import train
from benchmark.basis import scalar_basis, spin2_basis
from benchmark.maps import peak_spectrum, sky_mask
from benchmark.networks import NNhealpixCNN, SpectrumRegression

ARCHS = list(train.RECIPE)


# ---------------------------------------------------------------- harmonics at the pixels

def test_scalar_basis_addition_theorem():
    ell, Y = scalar_basis(8, 12)
    for q in (0, 3, 12):
        assert np.allclose((Y[:, ell == q] ** 2).sum(1), (2 * q + 1) / (4 * np.pi))


def test_spin2_basis_matches_healpy_eb():
    ell, YE, YB = spin2_basis(8, 10)
    d = YE @ np.random.default_rng(0).standard_normal(ell.size)
    cl = hp.anafast([np.zeros(768), d[:768], d[768:]], lmax=10, pol=True, iter=10)
    assert cl[2].max() < 1e-6 * cl[1].max()
    assert np.isclose((YB**2).sum() * hp.nside2pixarea(8), ell.size, rtol=1e-2)  # Q^2 + U^2 of a mode integrates to one


# ---------------------------------------------------------------- NNhealpix

def test_nnhealpix_has_the_layout_of_kt19():
    net = NNhealpixCNN(16, in_channels=2, out_channels=2)
    assert sum(q.numel() for q in net.parameters()) == 46802
    assert net(torch.randn(3, 2, 3072)).shape == (3, 2)
    assert int((net.blocks[0].neighbours == 3072).any(1).sum()) == 24  # KT19: 24 pixels have 7 neighbors


def test_nnhealpix_convolution_reads_the_neighbors():
    conv, x = NNhealpixCNN(16, in_channels=1, out_channels=1).blocks[0], torch.zeros(1, 3072, 1)
    x[0, 1000, 0] = 1.0
    touched = torch.where(conv(x).abs().sum(-1)[0] > 0)[0].numpy()
    near = np.unique(np.r_[1000, hp.get_all_neighbours(16, 1000, nest=True)] // 4)
    assert set(touched) <= set(near)


def test_nnhealpix_block_averages_the_children_of_each_pixel():
    """With a filter that only copies the pixel, one block must be healpy's own degrading of the RING map."""
    net = NNhealpixCNN(16, in_channels=2, out_channels=2)
    with torch.no_grad():
        net.blocks[0].linear.weight.zero_()
        net.blocks[0].linear.weight[0, 1] = 1.0  # central pixel (first of nine) of the second channel
    x, out = np.random.default_rng(0).uniform(1, 2, (1, 2, 3072)), {}
    net.blocks[0].register_forward_hook(lambda m, i, o: out.update(block=o))
    net(torch.tensor(x, dtype=torch.float32))
    want = hp.ud_grade(x[0, 1], 8, order_in="RING", order_out="NESTED")
    assert np.allclose(out["block"][0, :, 0].detach().numpy(), want, atol=1e-5)


# ---------------------------------------------------------------- spectrum regression

@pytest.mark.parametrize("f_sky", [1.0, 0.05])
def test_regression_reads_the_pseudo_spectra(polarization, f_sky):
    m = polarization[0][0] * sky_mask(f_sky)
    f = SpectrumRegression(16, 2, 2).features(torch.tensor(m[None], dtype=torch.float32))[0].numpy()
    ee, bb, _, eb = hp.anafast([0 * m[0], *m], lmax=47, iter=0)[[1, 2, 3, 4]]
    ee, bb, eb = ee[2:], bb[2:], eb[2:]
    assert np.allclose(f, np.r_[np.log(ee), np.log(bb), eb / np.sqrt(ee * bb)], atol=2e-3)
    f = SpectrumRegression(16, 1, 0).features(torch.tensor(m[:1, None], dtype=torch.float32))[0].numpy()
    assert np.allclose(f, np.log(hp.anafast(m[0], lmax=47, iter=0))[2:], atol=1e-3)


def test_regression_normalization_is_part_of_the_network(polarization):
    net = SpectrumRegression(16, 2, 2)
    f = net.features(torch.tensor(polarization[0], dtype=torch.float32))
    net.set_normalization(f)
    seen = []
    net.net.register_forward_hook(lambda m, i, o: seen.append(i[0]))
    net(f)
    assert torch.allclose(seen[0].mean(0), torch.zeros(138), atol=1e-4) and torch.allclose(seen[0].std(0), torch.ones(138))
    copy = SpectrumRegression(16, 2, 2)
    copy.load_state_dict(net.state_dict())
    assert torch.equal(copy(f), net(f))


# ---------------------------------------------------------------- relations that hold for any implementation

@pytest.mark.parametrize("f_sky", [1.0, 0.1])
def test_turning_the_polarization_exchanges_e_and_b(polarization, f_sky):
    """(Q, U) -> (-U, Q)"""
    x = polarization[0][:4] * sky_mask(f_sky)
    x, y = (torch.tensor(v, dtype=torch.float32) for v in (x, np.stack([-x[:, 1], x[:, 0]], 1)))
    net = SpectrumRegression(16, 2, 2)
    a, b = net.features(x), net.features(y)
    assert torch.allclose(a[:, :46], b[:, 46:92], atol=2e-3) and torch.allclose(a[:, 46:92], b[:, :46], atol=2e-3)


def test_turning_the_sky_changes_no_spectrum(polarization):
    """By 90 degrees about the pole, which only permutes the pixels."""
    theta, phi = hp.pix2ang(16, np.arange(3072))
    turn = hp.ang2pix(16, theta, phi + np.pi / 2)
    assert len(set(turn)) == 3072
    x, net = torch.tensor(polarization[0][:4], dtype=torch.float32), SpectrumRegression(16, 2, 2)
    assert torch.allclose(net.features(x), net.features(x[..., turn]), atol=2e-3)


@pytest.mark.parametrize("arch", ARCHS)
def test_networks_memorize_a_few_maps_and_treat_maps_independently(arch):
    """Catches weights without a gradient, and predictions that depend on the other maps of the batch."""
    torch.manual_seed(0)
    sim = train.Simulator(2, 0, 0.5, None, torch.device("cpu"))
    par = sim.parameters(4, 3)
    x, y = sim.maps(par, torch.Generator().manual_seed(3)), torch.from_numpy((par - 12.5) / 4.33).float()
    net = train.build(arch, 2, sim.mask, 2)
    if arch == "regression":
        x = net.features(x)
        net.set_normalization(x)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(150):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        optimizer.step()
        if loss < 0.1:
            break
    assert loss < 0.1 < 0.3 * y.var()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    net.eval()
    with torch.no_grad():
        assert torch.allclose(net(x)[:3], torch.cat([net(x[i:i + 1]) for i in range(3)]), atol=1e-3)


# ---------------------------------------------------------------- facts quoted in the paper

def test_sky_and_signal_facts():
    mask = sky_mask(0.05)
    v = np.array(hp.pix2vec(16, np.flatnonzero(mask))).mean(1)
    lon, lat = hp.vec2ang(v, lonlat=True)
    assert lat[0] == pytest.approx(-24.7, abs=0.5) and lon[0] == pytest.approx(97.1, abs=0.5)
    small = mask
    for f in (0.1, 0.2, 0.5):  # nested caps
        big = sky_mask(f)
        assert big.mean() == pytest.approx(f, rel=0.02) and np.all(big[small])
        small = big
    ell = np.arange(48)
    rms = [np.sqrt(((2 * ell + 1) * peak_spectrum(ell, p)).sum() / 4 / np.pi) for p in (5, 20)]
    assert rms == [pytest.approx(3.4, abs=0.05), pytest.approx(6.4, abs=0.05)]
    # regularizing noise against the faintest signal modes
    assert np.sqrt(1e-5) / (1e-4 * hp.nside2resol(16)) == pytest.approx(500, rel=0.05)


def test_scalar_transform_of_q_and_u_mixes_multipoles():
    ell, YE, _ = spin2_basis(16, 47)
    k = [i for i, q in enumerate(ell) if q == 10][2 * 3 - 1]  # l = 10, real part of m = 3
    q, u = YE[:, k].reshape(2, -1)
    cl = sum(hp.anafast(m, lmax=47, iter=3) for m in (q, u)) * (2 * np.arange(48) + 1)
    share = cl / cl.sum()
    assert share[10] == pytest.approx(0.19, abs=0.01)
    assert share[6:18].sum() > 0.95 and share[6] > 1e-3 and share[17] > 1e-3
