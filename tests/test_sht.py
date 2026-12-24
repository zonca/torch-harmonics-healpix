"""The HEALPix transforms against healpy and against torch-harmonics."""

import healpy as hp
import numpy as np
import pytest
import torch
from torch_harmonics import InverseRealSHT

from torch_harmonics_healpix import HealpixSHT, InverseHealpixSHT

F64 = torch.float64


def random_alm(lmax, seed=0, lmin=0, fields=1):
    """healpy coefficients up to degree lmax - 1, and the same ones as (fields, lmax, lmax)."""
    ell, m = hp.Alm.getlm(lmax - 1)
    rng = np.random.default_rng(seed)
    alm = rng.standard_normal((fields, len(ell))) + 1j * rng.standard_normal((fields, len(ell))) * (m > 0)
    alm[:, ell < lmin] = 0
    grid = np.zeros((fields, lmax, lmax), complex)
    grid[:, ell, m] = alm
    return alm, torch.from_numpy(grid)


@pytest.mark.parametrize("nside", [1, 2, 8, 32])
def test_transforms_of_scalar_maps_are_those_of_healpy(nside):
    lmax = 3 * nside
    alm, grid = random_alm(lmax)
    m = InverseHealpixSHT(nside, dtype=F64)(grid)[0].numpy()
    want = hp.alm2map(alm[0], nside, lmax=lmax - 1, pixwin=False)
    assert np.allclose(m, want, atol=1e-10 * want.std())
    x = np.random.default_rng(1).standard_normal(12 * nside**2)  # not band-limited
    got = HealpixSHT(nside, dtype=F64)(torch.from_numpy(x)).numpy()
    ell, order = hp.Alm.getlm(lmax - 1)
    assert np.allclose(got[ell, order], hp.map2alm(x, lmax=lmax - 1, iter=0), atol=1e-12)
    assert np.all(got[np.triu_indices(lmax, 1)] == 0)  # m > l


@pytest.mark.parametrize("nside", [2, 8, 32])
def test_transforms_of_polarization_are_those_of_healpy(nside):
    lmax = 3 * nside
    alm, grid = random_alm(lmax, lmin=2, fields=2)
    m = InverseHealpixSHT(nside, spin=2, dtype=F64)(grid).numpy()
    want = np.array(hp.alm2map_spin(alm, nside, 2, lmax - 1))
    assert np.allclose(m, want, atol=1e-10 * want.std())
    x = np.random.default_rng(1).standard_normal((2, 12 * nside**2))
    got = HealpixSHT(nside, spin=2, dtype=F64)(torch.from_numpy(x)).numpy()
    ell, order = hp.Alm.getlm(lmax - 1)
    assert np.allclose(got[:, ell, order], hp.map2alm_spin(x, 2, lmax=lmax - 1), atol=1e-12)


@pytest.mark.parametrize("spin", [0, 2])
def test_adjoint(spin):
    """The analysis is the transpose of the synthesis, times the area of a pixel."""
    nside, lmax = 4, 9
    x = torch.randn((2, 192) if spin else 192, dtype=F64)
    _, a = random_alm(lmax, lmin=spin, fields=2 if spin else 1)
    a = a if spin else a[0]
    y = InverseHealpixSHT(nside, lmax, spin=spin, dtype=F64)(a)
    b = HealpixSHT(nside, lmax, spin=spin, dtype=F64)(x)
    weight = 1.0 + (torch.arange(lmax) > 0)
    assert torch.isclose((x * y).sum() * 4 * np.pi / 192, ((a.conj() * b).real * weight).sum())


def test_round_trip_of_a_band_limited_map():
    """Equal pixel weights are accurate to about a percent, and least squares with autograd is exact."""
    nside, lmax = 16, 25
    _, a = random_alm(lmax)
    synthesis, analysis = InverseHealpixSHT(nside, lmax, dtype=F64), HealpixSHT(nside, lmax, dtype=F64)
    m = synthesis(a)
    b = analysis(m)
    assert 0 < (b - a).abs().max() < 0.05
    for _ in range(12):
        b = b + analysis(m - synthesis(b))
    assert torch.allclose(a, b, atol=1e-10)


def test_coefficients_have_the_conventions_of_torch_harmonics():
    """The same coefficients give the same function on a HEALPix map and on a torch-harmonics grid."""
    nside, lmax, nlat, nlon = 64, 12, 25, 48
    _, a = random_alm(lmax)
    grid = InverseRealSHT(nlat, nlon, lmax=lmax, mmax=lmax, grid="equiangular")(a)[0].numpy()
    m = InverseHealpixSHT(nside, lmax, dtype=F64)(a)[0].numpy()
    theta, phi = np.pi * np.arange(nlat) / (nlat - 1), 2 * np.pi * np.arange(nlon) / nlon
    near = hp.get_interp_val(m, *np.meshgrid(theta, phi, indexing="ij"))
    assert np.abs(near - grid).max() < 0.02 * grid.std()


def test_batches_devices_and_precision():
    sht = HealpixSHT(4, 6, 3, spin=2)
    x = torch.randn(5, 3, 2, 192)
    a = sht(x)
    assert a.shape == (5, 3, 2, 6, 3) and a.dtype == torch.complex64
    assert torch.allclose(a[4, 1], sht(x[4, 1]), atol=1e-6)
    y = InverseHealpixSHT(4, 6, 3, spin=2)(a)
    assert y.shape == x.shape and y.dtype == torch.float32
    assert torch.allclose(a, HealpixSHT(4, 6, 3, spin=2, dtype=F64)(x).to(a.dtype), atol=1e-5)
    assert not sht.state_dict()  # nothing to store: the tables are computed again
    assert "nside=4" in repr(sht)


@pytest.mark.parametrize("spin", [0, 2])
def test_gradients(spin):
    x = torch.randn((2, 48) if spin else 48, dtype=F64, requires_grad=True)
    sht, isht = HealpixSHT(2, 4, spin=spin, dtype=F64), InverseHealpixSHT(2, 4, spin=spin, dtype=F64)
    assert torch.autograd.gradcheck(lambda q: torch.view_as_real(sht(q)), x)
    assert torch.autograd.gradcheck(lambda q: isht(sht(q)), x)


def test_wrong_input_is_refused():
    with pytest.raises(ValueError, match="spin must be 0 or 2"):
        HealpixSHT(4, spin=1)
    with pytest.raises(ValueError, match="expected"):
        HealpixSHT(4)(torch.zeros(3, 100))
    with pytest.raises(ValueError, match="expected"):
        HealpixSHT(4, spin=2)(torch.zeros(3, 192))
    with pytest.raises(ValueError, match="expected"):
        InverseHealpixSHT(4, 5)(torch.zeros(6, 6, dtype=torch.complex64))
