"""input_information.py against brute force, and against the exact posterior of the paper."""
import json

import numpy as np
import pytest

import input_information


@pytest.fixture(scope="module")
def problem():
    """Four simulated maps, and the dense matrix B = (4 pi / N_pix) Y^T Y."""
    ell, YE, YB = input_information.spin2_basis(16, 47)
    Y, rng = np.hstack([YE, YB]), np.random.default_rng(1)
    cl = np.exp(-(np.r_[ell, ell] - np.repeat([9.0, 14.0], len(ell))) ** 2 / 50) + 1e-5
    maps = (np.sqrt(cl) * rng.standard_normal((4, len(cl)))) @ Y.T
    input_information.setup(Y, ell, maps)
    return ell, 4 * np.pi / 3072 * Y.T @ Y, maps, Y


def test_blocks_cover_every_mode_once_and_lose_nothing(problem):
    ell, B, *_ = problem
    for k, keep in enumerate((np.arange(2 * len(ell)), np.flatnonzero(np.r_[ell, ell] <= 32))):
        rebuilt, rows = np.zeros_like(B), []
        for r, c, R in input_information.P["blocks"][k]:
            rebuilt[np.ix_(r, c)] = R
            rows += list(r)
        assert sorted(rows) == list(keep)
        assert np.abs(rebuilt[keep] - B[keep]).max() < 1e-8


def test_likelihoods_equal_the_dense_ones(problem):
    """All the information (alm47) against the diagonal likelihood of the true coefficients, alm32 and cl47 against dense matrices."""
    ell, B, maps, Y = problem
    l2 = np.r_[ell, ell]
    alm = np.linalg.solve(B, 4 * np.pi / 3072 * Y.T @ maps.T)
    keep = l2 <= 32
    got, want = [], []
    for peaks in ((9.0, 14.0), (9.3, 13.6)):
        cl = np.exp(-(l2 - np.repeat(peaks, len(ell))) ** 2 / 50) + 1e-5
        M = (B * cl) @ B.T
        S = M[np.ix_(keep, keep)]
        x = (B @ alm)[keep]
        diag = -0.5 * (alm**2 / cl[:, None]).sum(0) - 0.5 * np.log(cl).sum()
        dense = -0.5 * (x * np.linalg.solve(S, x)).sum(0) - 0.5 * np.linalg.slogdet(S)[1]
        band = l2 - 2 + 46 * np.repeat([0, 1], len(ell))
        G = np.eye(92)[band].T / np.tile(2 * np.arange(2, 48) + 1.0, 2)[:, None]
        m, C = G @ np.diag(M), 2 * G @ M**2 @ G.T
        d = G @ (B @ alm) ** 2 - m[:, None]
        spectra = -0.5 * (d * np.linalg.solve(C, d)).sum(0) - 0.5 * np.linalg.slogdet(C)[1]
        got.append(input_information.log_likelihoods(peaks))
        want.append(np.stack([diag, dense, spectra]))
    # constants do not matter: compare the change of the likelihood with the parameters
    assert np.allclose(got[1] - got[0], want[1] - want[0], rtol=1e-4, atol=1e-3)


def test_stored_result_agrees_with_the_exact_posterior():
    """With all the coefficients nothing is lost; each further compression can only lose information."""
    import pathlib
    root = pathlib.Path(input_information.__file__).parent / "results"
    r = json.loads((root / "input_information.json").read_text())
    exact = np.mean(json.loads((root / "exact" / "exact_t2_fsky1_noise0_K32_reg0.0001.json").read_text())["pct_mean_est"])
    assert r["n_maps"] == 1000 and r["alm47"] == pytest.approx(exact, rel=0.01)
    assert r["alm47"] < min(r["alm32"], r["cl47"])
    assert all(0.9 < x < 1.5 for v in r["pull_std"].values() for x in v)  # the grid of the likelihoods is fine enough


def test_interpolated_posterior_of_a_gaussian():
    """Mean and width of a posterior known in closed form, with enough nodes."""
    K, center, sd = 24, np.array([9.0, 14.0]), np.array([0.8, 1.1])
    x = np.cos(np.pi * (np.arange(K) + 0.5) / K)
    node = 12.5 + 7.5 * x
    lnl = -0.5 * ((node[:, None] - center[0]) / sd[0]) ** 2 - 0.5 * ((node[None] - center[1]) / sd[1]) ** 2
    V = np.polynomial.chebyshev.chebvander
    W = V((input_information.PEAKS - 12.5) / 7.5, K - 1) @ np.linalg.inv(V(x, K - 1))
    assert np.allclose(input_information.posterior(lnl, W), [center, sd], rtol=1e-3)
