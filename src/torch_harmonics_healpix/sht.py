"""Spherical harmonic transforms between HEALPix maps and torch-harmonics coefficients.

``HealpixSHT`` and ``InverseHealpixSHT`` are the HEALPix counterparts of
``torch_harmonics.RealSHT`` and ``torch_harmonics.InverseRealSHT``: same normalization,
same phase convention, same layout ``(..., lmax, mmax)`` of the complex coefficients.
They are also those of healpy, ``a[l, m] == alm[healpy.Alm.getidx(lmax - 1, l, m)]``.

HEALPix pixels lie on 4 nside - 1 rings of constant latitude, so each transform is a
Fourier sum along the rings followed by a Legendre sum over them. The memory grows as
nside^3, against nside^4 for the dense matrix of the harmonics at the pixels.
"""

import math

import numpy as np
import torch
import torch.nn as nn
from torch_harmonics.legendre import legpoly


def _rings(nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cos(theta) and number of pixels of each ring, and longitude of its first pixel (RING ordering)."""
    i = np.arange(1, 4 * nside)
    cap = np.minimum(i, 4 * nside - i)  # ring counted from the nearest pole
    polar = cap < nside
    z = np.where(polar, np.sign(2 * nside - i) * (1 - cap**2 / (3 * nside**2)), 4 / 3 - 2 * i / (3 * nside))
    n = 4 * np.minimum(cap, nside)
    half = polar | ((i - nside) % 2 == 0)  # rings whose first pixel is half a pixel from zero longitude
    return z, n, np.where(half, np.pi / n, 0.0)


def _legendre(nside: int, lmax: int, mmax: int, spin: int) -> torch.Tensor:
    """Theta part of the harmonics at the rings, (mmax, lmax, rings), or (2, ...) for spin 2.

    For spin 2 these are minus F^+ and F^- of Kamionkowski et al. (1997), the real functions that
    take E and B to Q and U. The sign gives the polarization convention of HEALPix.
    """
    z = torch.from_numpy(_rings(nside)[0])
    P: torch.Tensor = legpoly(mmax, lmax, z)
    if spin == 0:
        return P
    ell = torch.arange(lmax, dtype=torch.float64)[None, :, None]
    m = torch.arange(mmax, dtype=torch.float64)[:, None, None]
    s2 = 1 - z**2
    # P_{l-1,m} with the normalization of l, times l + m
    lower = torch.zeros_like(P)
    lower[:, 1:] = P[:, :-1]
    lower = lower * torch.sqrt(torch.clamp((2 * ell + 1) / torch.clamp(2 * ell - 1, min=1) * (ell**2 - m**2), min=0))
    norm = 2 / torch.sqrt(torch.clamp((ell + 2) * (ell + 1) * ell * (ell - 1), min=1)) * (ell >= 2)
    plus = norm * (((ell - m**2) / s2 + ell * (ell - 1) / 2) * P - z / s2 * lower)
    minus = norm * m / s2 * ((ell - 1) * z * P - lower)
    return torch.stack([plus, minus])


class _HealpixTransform(nn.Module):
    """Ring geometry and Legendre functions shared by the two directions."""

    phase: torch.Tensor
    pixel: torch.Tensor
    twice: torch.Tensor
    legendre: torch.Tensor

    def __init__(self, nside: int, lmax: int | None = None, mmax: int | None = None, spin: int = 0,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        if spin not in (0, 2):
            raise ValueError(f"spin must be 0 or 2, not {spin}")
        self.nside, self.spin = nside, spin
        self.npix = 12 * nside**2
        self.lmax = 3 * nside if lmax is None else lmax
        self.mmax = min(self.lmax, self.lmax if mmax is None else mmax)
        _, n, phi0 = _rings(nside)
        # rings are padded to 4 nside pixels; the padding points to an extra pixel of value zero
        j = np.arange(4 * nside)  # pixel along the ring
        used = j < n[:, None]
        pixel = np.where(used, (np.cumsum(n) - n)[:, None] + j, self.npix)
        self.register_buffer("pixel", torch.from_numpy(pixel), persistent=False)
        arg = (phi0[:, None] + 2 * np.pi * j / n[:, None])[..., None] * np.arange(self.mmax)
        phase = np.stack([np.cos(arg), np.sin(arg)], -1) * used[..., None, None]
        self.register_buffer("phase", torch.from_numpy(phase).to(dtype), persistent=False)
        # in the synthesis, the orders -m are the complex conjugates of the orders m
        twice = 1.0 + (torch.arange(self.mmax) > 0)
        self.register_buffer("twice", twice[:, None].to(dtype), persistent=False)
        self.register_buffer("legendre", _legendre(nside, self.lmax, self.mmax, spin).to(dtype), persistent=False)

    def extra_repr(self) -> str:
        return f"nside={self.nside}, lmax={self.lmax}, mmax={self.mmax}, spin={self.spin}"


class HealpixSHT(_HealpixTransform):
    """Harmonic coefficients of HEALPix maps in RING ordering.

    ``a_lm = 4 pi / npix * sum_p m_p Y*_lm(p)``, which is ``healpy.map2alm(..., iter=0)``.
    Set the pixels outside a mask to zero to get the pseudo-coefficients of the observed sky.

    Args:
        nside: resolution of the maps.
        lmax: number of degrees, as in torch-harmonics: the highest degree is ``lmax - 1``. The
            default is ``3 * nside``.
        mmax: number of orders, by default ``lmax``.
        spin: 0 for scalar maps, 2 for Stokes Q and U (HEALPix polarization convention).
        dtype: precision of the transform, ``torch.float32`` or ``torch.float64``.

    Shape:
        spin 0: ``(..., npix)`` to complex ``(..., lmax, mmax)``;
        spin 2: ``(..., 2, npix)`` with Q, U to ``(..., 2, lmax, mmax)`` with E, B.
    """

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        if maps.shape[-1] != self.npix or (self.spin == 2 and maps.shape[-2:-1] != (2,)):
            raise ValueError(f"expected (..., {'2, ' if self.spin else ''}{self.npix}), got {tuple(maps.shape)}")
        maps = maps.to(self.phase.dtype)
        rings = nn.functional.pad(maps, (0, 1))[..., self.pixel] * (4 * math.pi / self.npix)
        f = torch.einsum("...rj,rjmc->...mrc", rings, self.phase)
        f = f * f.new_tensor([1.0, -1.0])  # exp(-i m phi)
        if self.spin == 0:
            a = torch.einsum("...mrc,mlr->...lmc", f, self.legendre)
        else:
            turned = torch.stack([-f[..., 1], f[..., 0]], -1)  # times i
            plus, minus = self.legendre
            q, u = f.unbind(-4)
            iq, iu = turned.unbind(-4)
            e = torch.einsum("...mrc,mlr->...lmc", q, plus) + torch.einsum("...mrc,mlr->...lmc", iu, minus)
            b = torch.einsum("...mrc,mlr->...lmc", u, plus) - torch.einsum("...mrc,mlr->...lmc", iq, minus)
            a = torch.stack([e, b], -4)
        return torch.view_as_complex(a.contiguous())


class InverseHealpixSHT(_HealpixTransform):
    """HEALPix maps in RING ordering from harmonic coefficients, as ``healpy.alm2map``.

    The arguments and the shapes are those of ``HealpixSHT``, with input and output exchanged.
    The synthesis is exact at any resolution of the map.
    """

    def forward(self, alm: torch.Tensor) -> torch.Tensor:
        shape = ((2,) if self.spin else ()) + (self.lmax, self.mmax)
        if alm.shape[alm.dim() - len(shape):] != shape:
            raise ValueError(f"expected (..., {str(shape)[1:-1]}), got {tuple(alm.shape)}")
        a = torch.view_as_real(alm).to(self.phase.dtype) * self.twice
        if self.spin == 0:
            f = torch.einsum("...lmc,mlr->...mrc", a, self.legendre)
        else:
            turned = torch.stack([-a[..., 1], a[..., 0]], -1)
            plus, minus = self.legendre
            e, b = a.unbind(-4)
            ie, ib = turned.unbind(-4)
            q = torch.einsum("...lmc,mlr->...mrc", e, plus) + torch.einsum("...lmc,mlr->...mrc", ib, minus)
            u = torch.einsum("...lmc,mlr->...mrc", b, plus) - torch.einsum("...lmc,mlr->...mrc", ie, minus)
            f = torch.stack([q, u], -4)
        f = f * f.new_tensor([1.0, -1.0])  # real part of f exp(i m phi)
        rings = torch.einsum("...mrc,rjmc->...rj", f, self.phase)
        out: torch.Tensor = rings[..., self.pixel < self.npix]
        return out
