"""Tests for the Test 2 MCMC baseline (CPU, no CAMB required).

  - mcmc_estimate_ell_ep_bp: exact-likelihood ℓ_Ep/ℓ_Bp recovery on full sky
  - evaluate_mcmc_test2: harness smoke test
"""

import numpy as np

from torch_harmonics_healpix.data_generation_test2 import (
    generate_polarization_map,
    NSIDE,
    LMAX,
    SIGMA_P,
)
from torch_harmonics_healpix.mcmc_baselines_test2_3 import (
    mcmc_estimate_ell_ep_bp,
    evaluate_mcmc_test2,
)


class TestMcmcTest2Estimator:
    """Exact-likelihood ℓ_Ep/ℓ_Bp estimation from Q/U maps."""

    def test_recovery_full_sky(self):
        """On a noiseless full-sky map the fit should land near the truth."""
        ell_ep_true, ell_bp_true = 12.0, 8.0
        q, u = generate_polarization_map(
            ell_ep_true, ell_bp_true, NSIDE, LMAX, SIGMA_P, 0.0,
            np.random.default_rng(42),
        )
        ell_ep, ell_bp = mcmc_estimate_ell_ep_bp(q, u, SIGMA_P, LMAX, NSIDE, 1.0)
        assert abs(ell_ep - ell_ep_true) < 3.0, \
            f"ell_ep estimate {ell_ep:.1f} too far from {ell_ep_true}"
        assert abs(ell_bp - ell_bp_true) < 3.0, \
            f"ell_bp estimate {ell_bp:.1f} too far from {ell_bp_true}"

    def test_bounds_enforced(self):
        """Estimates must stay inside the [5, 20] fit bounds."""
        for ep, bp in [(5.5, 5.5), (19.5, 19.5)]:
            q, u = generate_polarization_map(
                ep, bp, NSIDE, LMAX, SIGMA_P, 0.0, np.random.default_rng(1)
            )
            est_ep, est_bp = mcmc_estimate_ell_ep_bp(q, u, SIGMA_P, LMAX, NSIDE, 1.0)
            assert 5.0 <= est_ep <= 20.0
            assert 5.0 <= est_bp <= 20.0

    def test_partial_sky_runs(self):
        """With the f_sky correction the estimator must still run and stay bounded
        (accuracy degrades at low f_sky by design — E/B leakage is uncorrected)."""
        from torch_harmonics_healpix.data_generation_test2 import create_sky_mask

        q, u = generate_polarization_map(
            12.0, 8.0, NSIDE, LMAX, SIGMA_P, 0.0, np.random.default_rng(3)
        )
        mask = create_sky_mask(0.5, NSIDE, np.random.default_rng(3)).astype(np.float32)
        est_ep, est_bp = mcmc_estimate_ell_ep_bp(
            q * mask, u * mask, SIGMA_P, LMAX, NSIDE, 0.5
        )
        assert 5.0 <= est_ep <= 20.0
        assert 5.0 <= est_bp <= 20.0


class TestEvaluateMcmcTest2:
    """Smoke test of the evaluation harness."""

    def test_smoke_full_sky(self):
        result = evaluate_mcmc_test2(n_maps=2, f_sky=1.0, seed=42)
        assert result["n_maps"] == 2
        assert result["f_sky"] == 1.0
        assert np.isfinite(result["ep_pct_error"])
        assert np.isfinite(result["bp_pct_error"])
        assert result["ep_pct_error"] >= 0
        assert result["bp_pct_error"] >= 0
        assert result["time_per_map"] > 0

