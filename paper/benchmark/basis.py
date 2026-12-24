"""Real orthonormal harmonic basis of band-limited HEALPix maps, as dense matrices.

At N_side = 16 and l_max = 47 the spherical harmonic synthesis operator fits in
memory (3072 pixels x 2304 modes), which makes exact statements about the
Gaussian fields of the benchmark cheap: a map is ``Y @ (sqrt(C_l) * g)`` with
``g`` standard normal, and its pixel covariance is ``Y diag(C_l) Y^T``.  The
columns are normalized such that this reproduces ``healpy.synfast``.
"""

import functools

import healpy as hp
import numpy as np


def _modes(lmax: int, lmin: int) -> list[tuple[int, int, complex]]:
    """(l, m, a_lm) of each real unit-variance mode, m = 0 first."""
    out: list[tuple[int, int, complex]] = []
    for ell in range(lmin, lmax + 1):
        out.append((ell, 0, 1.0 + 0j))
        for m in range(1, ell + 1):
            out.append((ell, m, 2**-0.5 + 0j))
            out.append((ell, m, 1j * 2**-0.5))
    return out


@functools.lru_cache
def scalar_basis(nside: int, lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (ell of each column, Y) with Y of shape (npix, (lmax+1)^2)."""
    modes = _modes(lmax, 0)
    Y = np.empty((hp.nside2npix(nside), len(modes)))
    for k, (ell, m, val) in enumerate(modes):
        alm = np.zeros(hp.Alm.getsize(lmax), complex)
        alm[hp.Alm.getidx(lmax, ell, m)] = val
        Y[:, k] = hp.alm2map(alm, nside, lmax=lmax, pixwin=False)
    return np.array([x[0] for x in modes]), Y


@functools.lru_cache
def spin2_basis(nside: int, lmax: int, rows: tuple[int, ...] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ell, Y_E, Y_B); rows are the stacked (Q, U) pixels, 2 * npix, or some of them."""
    modes = _modes(lmax, 2)
    use = np.arange(2 * hp.nside2npix(nside)) if rows is None else np.array(rows)
    YE = np.empty((len(use), len(modes)))
    YB = np.empty((len(use), len(modes)))
    zero = np.zeros(hp.Alm.getsize(lmax), complex)
    for k, (ell, m, val) in enumerate(modes):
        alm = zero.copy()
        alm[hp.Alm.getidx(lmax, ell, m)] = val
        YE[:, k] = np.concatenate(hp.alm2map_spin([alm, zero], nside, 2, lmax))[use]
        YB[:, k] = np.concatenate(hp.alm2map_spin([zero, alm], nside, 2, lmax))[use]
    return np.array([x[0] for x in modes]), YE, YB
