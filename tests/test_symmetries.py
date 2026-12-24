"""Relations that must hold whatever the implementation: symmetries, learning, facts quoted in the paper.

* Turning the polarization by 45 degrees, (Q, U) -> (-U, Q), exchanges E and B.
* Turning the sky by 90 degrees about the pole permutes the HEALPix pixels exactly and
  changes neither the spectra nor the parameters.
* Every architecture must be able to memorize a few maps, and its prediction for a map
  must not depend on the other maps of the batch.
"""

import functools
import re

import healpy as hp
import numpy as np
import pytest
import torch

from torch_harmonics_healpix.data_generation import generate_map
from torch_harmonics_healpix.data_generation_test2 import create_sky_mask, generate_polarization_map
from torch_harmonics_healpix.harmonic_basis import spin2_basis
from torch_harmonics_healpix.healpix_resample import HealpixToEquiangular
from torch_harmonics_healpix.models.multires_spectral_cnn import MultiResSpectralCNN
from torch_harmonics_healpix.models.nnhealpix import NNhealpixCNN
from torch_harmonics_healpix.models.spectral_cnn import SpectralCNN

from .script_loader import load_script

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def controls():
    mod = load_script("train_controls")
    mod.spin2_basis = functools.lru_cache(spin2_basis)
    return mod


@pytest.fixture(scope="module")
def qu():
    """Unmasked maps from healpy, and their parameters."""
    rng = np.random.default_rng(8)
    lab = rng.uniform(5, 20, (32, 2))
    return np.array([generate_polarization_map(e, b, rng=rng) for e, b in lab]), lab


def quarter_turn():
    """Pixel index that turns a RING map by 90 degrees about the pole."""
    theta, phi = hp.pix2ang(16, np.arange(3072))
    return hp.ang2pix(16, theta, phi + np.pi / 2)


def swap_eb(x):
    """Maps whose E modes are the B modes of x, and the other way round (up to a sign)."""
    return np.stack([-x[:, 1], x[:, 0]], 1)


@pytest.mark.parametrize("fsky", [1.0, 0.1])
def test_regression_and_spin2_inputs_exchange_e_and_b(controls, qu, fsky):
    from torch_harmonics_healpix.models.spin2_spectral_cnn import Spin2SpectralCNN
    mask = create_sky_mask(fsky, 16, np.random.default_rng(0)).astype(np.float32)
    x, y = (torch.tensor(v * mask, dtype=torch.float32) for v in (qu[0][:4], swap_eb(qu[0][:4])))
    mlp = controls.PseudoClMLP(controls.Simulator(2, 0, fsky, None, CPU), 2)
    a, b = mlp.features(x), mlp.features(y)
    assert torch.allclose(a[:, :46], b[:, 46:92], atol=2e-3) and torch.allclose(a[:, 46:92], b[:, :46], atol=2e-3)
    front = Spin2SpectralCNN(mask)
    a, b = front.eb_maps(x), front.eb_maps(y)
    assert torch.allclose(a[:, 0].abs(), b[:, 1].abs(), atol=1e-4 * float(a.abs().max()))
    assert torch.allclose(a[:, 1].abs(), b[:, 0].abs(), atol=1e-4 * float(a.abs().max()))


def test_exact_posterior_exchanges_e_and_b(tmp_path, monkeypatch, qu):
    import h5py

    from .script_loader import run_main
    class NoExtraNoise:
        standard_normal = staticmethod(np.zeros)

    mod, out = load_script("exact_posterior"), []
    x = qu[0] + np.random.default_rng(4).standard_normal(qu[0].shape)
    mask = create_sky_mask(0.05, 16, np.random.default_rng(0)).astype(np.float32)
    for name, maps, lab in (("a", x, qu[1]), ("b", swap_eb(x), qu[1][:, ::-1])):
        (tmp_path / name).mkdir()
        with h5py.File(tmp_path / name / "test2_cnn_fsky0.05.h5", "w") as h:
            h["maps"], h["ell_ep_bp"] = maps.astype(float), lab
            h["mask"] = mask
        # the unit noise is already in the maps: the script must only account for it
        with monkeypatch.context() as mp:
            mp.setattr(mod.np.random, "default_rng", lambda seed: NoExtraNoise)
            run_main(mod, "--test", 2, "--f_sky", 0.05, "--K", 10, "--reg", 1.0, "--test_sets", tmp_path / name,
                     "--outdir", tmp_path / name)
        out.append(np.load(tmp_path / name / "exact_t2_fsky0.05_noise0_K10_reg1.npz")["mean"])
    assert np.allclose(out[0], out[1][:, ::-1], atol=1e-6)


def test_quarter_turn_changes_no_spectrum(controls, qu):
    turn = quarter_turn()
    assert len(set(turn)) == 3072
    mlp = controls.PseudoClMLP(controls.Simulator(2, 0, 1.0, None, CPU), 2)
    x = torch.from_numpy(qu[0][:4])
    assert torch.allclose(mlp.features(x), mlp.features(x[..., turn]), atol=2e-3)


@pytest.mark.parametrize("test", [1, 2])
def test_spectral_networks_ignore_a_quarter_turn(qu, monkeypatch, test):
    """The weights depend on m, but a rotation about the pole only changes the phase of a_lm."""
    torch.manual_seed(0)
    if test == 1:
        net = MultiResSpectralCNN(nside=16, hidden_channels=32, num_blocks=4, in_channels=1, out_channels=1)
        x = torch.from_numpy(np.array([generate_map(p, rng=np.random.default_rng(1)) for p in (7, 16)]))[:, None]
    else:
        net = SpectralCNN(in_channels=3, out_channels=2, nside=16, hidden_channels=32, num_blocks=4)
        x = torch.cat([torch.from_numpy(qu[0][:2]), torch.ones(2, 1, 3072)], 1)
    for m in net.modules():  # sensible normalization, without which an untrained network ignores its input
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 1.0
    if test == 1:
        # start from the grid of the first block: the interpolation to it, unlike the ones
        # between blocks, moves the grid points and does not wrap around in longitude
        assert isinstance(net.downsamplers[0], torch.nn.Upsample) and net.to_equi.nlat == 32
        grid = torch.nn.functional.interpolate(net.to_equi(x), scale_factor=1.5, mode="nearest")[:, 0]
        assert grid.shape == (2, 48, 96)
    else:
        grid = net.to_equi(x)
    net.to_equi = torch.nn.Identity()
    monkeypatch.setattr(net.to_equi, "npix", grid.shape[-1], raising=False)
    net(grid)
    net.eval()
    with torch.no_grad():
        a, b = net(grid), net(torch.roll(grid, grid.shape[-1] // 4, -1))
    spread = float((a[0] - a[1]).abs().max())
    assert spread > 0 and torch.allclose(a, b, atol=1e-3 * spread)


def test_resampling_reads_the_pixel_at_each_grid_point():
    """North to south and west to east, as torch-harmonics expects."""
    grid = HealpixToEquiangular(16)
    v = grid(torch.tensor(np.array(hp.pix2vec(16, np.arange(3072))), dtype=torch.float32)[None])[0].numpy()
    theta, phi = np.meshgrid(np.pi * np.arange(32) / 32, np.pi * np.arange(64) / 32, indexing="ij")
    cos = (v * np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])).sum(0)
    assert np.arccos(np.clip(cos, -1, 1)).max() < 1.05 * hp.max_pixrad(16)


@pytest.mark.parametrize("nlat", [32, 48])
def test_resampling_follows_a_quarter_turn(nlat):
    """Up to grid points that fall exactly on the border between two pixels."""
    index = HealpixToEquiangular(16, nlat, 2 * nlat).pixel_indices.reshape(nlat, 2 * nlat).numpy()
    differ = quarter_turn()[index] != np.roll(index, -nlat // 2, 1)
    theta, phi = np.meshgrid(np.pi * np.arange(nlat) / nlat, np.pi * np.arange(2 * nlat) / nlat, indexing="ij")
    near = np.array([hp.ang2pix(16, np.clip(theta + a, 0, np.pi), phi + b) for a in (-1e-7, 1e-7) for b in (-1e-7, 1e-7)])
    tie = (near != near[0]).any(0)
    assert not np.any(differ & ~tie & ~np.roll(tie, -nlat // 2, 1))


@pytest.mark.parametrize("arch", ["spectral", "nnhealpix", "spin2", "mlpcl"])
def test_networks_memorize_a_few_maps_and_treat_maps_independently(controls, arch):
    """Catches weights without a gradient and predictions that depend on the batch."""
    torch.manual_seed(0)
    sim = controls.Simulator(2, 0, 1.0, None, CPU)
    lab = torch.from_numpy(sim.labels(4, np.random.default_rng(3))[1].astype(np.float32))
    net = controls.build(arch, sim, 1.0, 2)
    x = sim.maps(lab, None, torch.Generator().manual_seed(3))
    if arch == "mlpcl":
        x = net.features(x)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    net.train()
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(x), lab)
        loss.backward()
        opt.step()
        if loss < 4:
            break
    assert loss < 4 < 0.3 * lab.var()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    net.eval()
    with torch.no_grad():
        assert torch.allclose(net(x)[:3], torch.cat([net(x[i:i + 1]) for i in range(3)]), atol=1e-3)


# ---------------------------------------------------------------- facts quoted in the paper

def test_resampling_facts():
    grid = HealpixToEquiangular(16)
    assert (grid.nlat, grid.nlon) == (32, 64) and len(torch.unique(grid.pixel_indices)) == 1736
    used, assumed = np.pi * np.arange(32) / 32, np.pi * np.arange(32) / 31
    assert np.degrees(np.abs(used - assumed).max()) == pytest.approx(5.6, abs=0.05)


def test_number_of_weights(controls):
    count = lambda net: sum(p.numel() for p in net.parameters())
    assert count(NNhealpixCNN(16, 2, 2)) == 46802
    assert count(SpectralCNN(in_channels=3, out_channels=2, nside=16, hidden_channels=32, num_blocks=4)) == pytest.approx(6.9e6, rel=0.01)
    assert count(MultiResSpectralCNN(nside=16, hidden_channels=32, num_blocks=4, in_channels=1, out_channels=1)) == pytest.approx(1.5e6, rel=0.04)


def test_sky_and_signal_facts():
    mask = create_sky_mask(0.05, 16, np.random.default_rng(0))
    v = np.array(hp.pix2vec(16, np.flatnonzero(mask))).mean(1)
    lon, lat = hp.vec2ang(v, lonlat=True)
    assert lat[0] == pytest.approx(-24.7, abs=0.5) and lon[0] == pytest.approx(97.1, abs=0.5)
    small = mask
    for f in (0.1, 0.2, 0.5):  # nested caps
        big = create_sky_mask(f, 16, np.random.default_rng(0))
        assert big.mean() == pytest.approx(f, rel=0.02) and np.all(big[small])
        small = big
    ell = np.arange(48)
    rms = [np.sqrt(((2 * ell + 1) * (np.exp(-(ell - p) ** 2 / 50) + 1e-5)).sum() / 4 / np.pi) for p in (5, 20)]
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


def test_test_names_of_the_archive_are_parsed():
    mod = load_script("validate_campaign")
    runs = mod.expected_runs()
    assert len(runs) == 204 and all(re.fullmatch(mod.NAME, r) for r in runs)
