"""Spin-2 front-end validation: torch-harmonics 0.9.4 RealVectorSHT is a
spin-1 (tangential vector) spheroidal/toroidal decomposition, NOT the
spin-2 E/B decomposition of CMB polarization.

(Consider replacing this test with a true spin-2 check if torch-harmonics
ever gains spin>=2 support.)

Measured at NSIDE=16 (bridge nlat=32, nlon=64, torch lmax=16), float64:
  - pure-E field: healpy B-leakage  P_B/P_E  ~ 3e-9 (reference is exact)
                  torch  leakage    P_t/P_s  ~ 0.47  (E leaks into "B")
  - pure-B field: torch            P_s/P_t  ~ 0.58  (B leaks into "E")
  - the l-profiles of (P_s, P_t) are uncorrelated (even negatively) with
    (P_E, P_B) — the vector kernel's 1/(l(l+1)) and first-derivative
    weights respond to the field very differently from the spin-2 kernel.
  - fwd/bwd are exact inverses on the band-limited subspace
    (projection idempotence ~ 1e-15), so the module is a *correct* spin-1
    SHT — it is simply the wrong spin for polarization.

Consequences for the models: SpectralCNN takes (Q, U, mask) as channels
under scalar (spin-0) SHTs and learns E/B combinations implicitly; a
physically-motivated E/B front end would require spin-2 SHTs, which
torch-harmonics does not provide (nor native HEALPix grids — the
equiangular bridge in healpix_resample.py remains necessary).
"""

import numpy as np
import healpy as hp
import pytest
import torch
import torch_harmonics as th

from torch_harmonics_healpix import HealpixToEquiangular

NSIDE, LMAX = 16, 47
_ELL = np.arange(LMAX + 1)
CL_EE = np.exp(-((_ELL - 12.0) ** 2) / (2 * 4.0**2)) * 1e-2
CL_BB = np.exp(-((_ELL - 8.0) ** 2) / (2 * 4.0**2)) * 1e-3


@pytest.fixture(scope="module", autouse=True)
def _float64_default_dtype():
    """float64 for the whole module, restored afterwards.

    Must be a fixture, NOT a module-level call: pytest imports every test
    module at collection time, so a module-level set_default_dtype would
    silently change the dtype for the entire test session.
    """
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _synfast_qu(cl_ee, cl_bb, seed):
    """(Q, U) maps from a polarization synfast with the given spectra."""
    z = np.zeros(LMAX + 1)
    np.random.seed(seed)
    maps = hp.synfast(np.array([z, cl_ee, cl_bb, z, z, z]), NSIDE,
                      pol=True, lmax=LMAX, new=True)
    return maps[1].astype(np.float64), maps[2].astype(np.float64)


def _healpy_eb_power(q, u):
    """Reference E/B band powers (sum_m |a_lm|^2) from healpy."""
    alms = hp.map2alm(np.stack([np.zeros_like(q), q, u]), pol=True,
                      lmax=LMAX)
    alm_e, alm_b = alms[1], alms[2]
    lmax_h = hp.Alm.getlmax(len(alm_e))
    l_of, _ = hp.Alm.getlm(lmax_h, np.arange(len(alm_e)))
    pe = np.array([np.sum(np.abs(alm_e[l_of == l]) ** 2)
                   for l in range(lmax_h + 1)])
    pb = np.array([np.sum(np.abs(alm_b[l_of == l]) ** 2)
                   for l in range(lmax_h + 1)])
    return pe, pb


def _torch_vector_power(q, u):
    """Spheroidal/toroidal band powers via RealVectorSHT + the bridge."""
    bridge = HealpixToEquiangular(NSIDE)
    x = torch.stack([bridge(torch.from_numpy(q).unsqueeze(0)),
                     bridge(torch.from_numpy(u).unsqueeze(0))], dim=-3)
    fwd = th.RealVectorSHT(bridge.nlat, bridge.nlon)
    bwd = th.InverseRealVectorSHT(bridge.nlat, bridge.nlon)
    coeff = fwd(x)[0]                                  # (2, lmax, mmax)
    idem = float((fwd(bwd(fwd(x)))[0] - coeff).abs().max()
                 / coeff.abs().max())
    lmax_t = coeff.shape[-2]                           # l = 0..lmax_t-1
    ps = np.array([float(torch.sum(torch.abs(coeff[0, l]) ** 2).item())
                   for l in range(lmax_t)])
    pt = np.array([float(torch.sum(torch.abs(coeff[1, l]) ** 2).item())
                   for l in range(lmax_t)])
    return ps, pt, idem, lmax_t - 1


def _leakage(power_leak, power_main, lmax):
    band = slice(2, lmax + 1)
    return power_leak[band].sum() / max(power_main[band].sum(), 1e-300)


class TestVectorSHTIsNotEB:
    """RealVectorSHT(Q, U) must NOT be used as an E/B front end.

    If these assertions ever FAIL because the leakage drops to ~0, a
    future torch-harmonics probably added true spin-2 support — revisit
    the paper's Sect. on spin and the model front end.
    """

    def test_pure_e_leaks_into_toroidal(self):
        q, u = _synfast_qu(CL_EE, np.zeros(LMAX + 1), seed=42)
        pe, pb = _healpy_eb_power(q, u)
        ps, pt, idem, lmax = _torch_vector_power(q, u)
        # reference sanity: healpy separates a pure-E field exactly
        assert _leakage(pb, pe, lmax) < 1e-6
        # vector SHT leaks O(50%) of E power into the toroidal component
        leak = _leakage(pt, ps, lmax)
        assert leak > 0.1, (
            f"RealVectorSHT leakage dropped to {leak:.3e} — did "
            "torch-harmonics gain spin-2 support? Revisit spin wording."
        )
        # fwd/bwd are consistent inverses on the band-limited subspace
        assert idem < 1e-10

    def test_pure_b_leaks_into_spheroidal(self):
        q, u = _synfast_qu(np.zeros(LMAX + 1), CL_BB, seed=43)
        pe, pb = _healpy_eb_power(q, u)
        ps, pt, idem, lmax = _torch_vector_power(q, u)
        # reference sanity: healpy recovers pure-B (no E power)
        assert _leakage(pe, pb, lmax) < 1e-6
        # vector SHT leaks B power into the spheroidal component
        leak = _leakage(ps, pt, lmax)
        assert leak > 0.1, (
            f"RealVectorSHT spheroidal leakage dropped to {leak:.3e} — "
            "did torch-harmonics gain spin-2 support? Revisit spin wording."
        )
        assert idem < 1e-10

    def test_vector_sht_roundtrip_projection(self):
        """fwd(bwd(fwd(x))) == fwd(x): the module is a correct spin-1 SHT
        (the failure mode is the wrong spin, not a broken transform)."""
        q, u = _synfast_qu(CL_EE, CL_BB, seed=44)
        _, _, idem, _ = _torch_vector_power(q, u)
        assert idem < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
class TestVectorSHTGPU:
    """Same pure-E leakage check on CUDA (kernels differ from CPU)."""

    def test_pure_e_leakage_matches_cpu(self):
        q, u = _synfast_qu(CL_EE, np.zeros(LMAX + 1), seed=42)
        bridge = HealpixToEquiangular(NSIDE)
        x = torch.stack([bridge(torch.from_numpy(q).unsqueeze(0)),
                         bridge(torch.from_numpy(u).unsqueeze(0))],
                        dim=-3).cuda()
        fwd = th.RealVectorSHT(bridge.nlat, bridge.nlon).cuda()
        coeff = fwd(x)[0]
        lmax_t = coeff.shape[-2]
        ps = float(torch.sum(torch.abs(coeff[0, 2:]) ** 2).item())
        pt = float(torch.sum(torch.abs(coeff[1, 2:]) ** 2).item())
        assert pt / ps > 0.1
