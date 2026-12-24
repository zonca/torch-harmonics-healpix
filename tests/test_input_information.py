"""scripts/input_information.py against brute force, and against the exact posterior of the paper."""
import json

import numpy as np
import pytest

from .script_loader import load_script


@pytest.fixture(scope="module")
def mod():
    return load_script("input_information")


@pytest.fixture(scope="module")
def problem(mod):
    """Four simulated maps, and the dense matrix B = (4 pi / N_pix) Y^T Y."""
    ell, YE, YB = mod.spin2_basis(16, 47)
    Y, rng = np.hstack([YE, YB]), np.random.default_rng(1)
    cl = np.exp(-(np.r_[ell, ell] - np.repeat([9.0, 14.0], len(ell))) ** 2 / 50) + 1e-5
    maps = (np.sqrt(cl) * rng.standard_normal((4, len(cl)))) @ Y.T
    mod.setup(Y, ell, maps)
    return ell, 4 * np.pi / 3072 * Y.T @ Y, maps, Y


def test_blocks_cover_every_mode_once_and_lose_nothing(mod, problem):
    ell, B, *_ = problem
    for k, keep in enumerate((np.arange(2 * len(ell)), np.flatnonzero(np.r_[ell, ell] <= 32))):
        rebuilt, rows = np.zeros_like(B), []
        for r, c, R in mod.P["blocks"][k]:
            rebuilt[np.ix_(r, c)] = R
            rows += list(r)
        assert sorted(rows) == list(keep)
        assert np.abs(rebuilt[keep] - B[keep]).max() < 1e-8


def test_likelihoods_equal_the_dense_ones(mod, problem):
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
        got.append(mod.log_likelihoods(peaks))
        want.append(np.stack([diag, dense, spectra]))
    # constants do not matter: compare the change of the likelihood with the parameters
    assert np.allclose(got[1] - got[0], want[1] - want[0], rtol=1e-4, atol=1e-3)


def test_stored_result_agrees_with_the_exact_posterior(mod):
    """With all the coefficients nothing is lost; each further compression can only lose information."""
    import pathlib
    root = pathlib.Path(mod.__file__).parents[1] / "results_v5"
    r = json.loads((root / "input_information.json").read_text())
    exact = json.loads((root / "error_origin.json").read_text())["exact_error"]
    assert r["n_maps"] == 1000 and r["alm47"] == pytest.approx(exact, rel=0.01)
    assert r["alm47"] < r["alm32"] < r["cl47"]
