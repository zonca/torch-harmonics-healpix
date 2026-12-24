"""error_origin.py recognizes an estimator that misses the faint multipoles."""

import json

import h5py
import numpy as np
import pytest

import error_origin
from benchmark.basis import spin2_basis

from helpers import run_main


def test_the_origin_of_the_errors_is_recognized(tmp_path, monkeypatch):
    rng, n = np.random.default_rng(3), 300
    basis = spin2_basis(16, 47)
    monkeypatch.setattr(error_origin, "spin2_basis", lambda *a: basis)
    ell, Y = basis[0], np.hstack(basis[1:])
    truth = rng.uniform(5, 20, (n, 2))
    cl = np.exp(-(ell - truth[..., None]) ** 2 / 50) + 1e-5
    alm = (np.sqrt(cl) * rng.standard_normal(cl.shape)).transpose(1, 2, 0)
    maps = (Y @ np.concatenate(alm)).T.reshape(n, 2, -1)
    with h5py.File(tmp_path / "test2_cnn_fsky1.0.h5", "w") as h:
        h["maps"], h["ell_ep_bp"] = maps.astype(np.float32), truth
    # coefficients from the maps; the optimum has unit slope and an error that grows with the noise
    got = error_origin.harmonic_coefficients(maps)[1]
    assert np.allclose(got, alm, atol=1e-8)
    e = [np.abs(error_origin.posterior_mean(ell, alm, s, rng) / truth - 1).mean() * 100 for s in (0, 1, 5)]
    assert e[0] == pytest.approx(0.55, abs=0.08) and 1.7 < e[1] / e[0] < 2.4 and 3.5 < e[2] / e[0] < 5.5
    (tmp_path / "networks").mkdir()
    blind = error_origin.posterior_mean(ell, alm, 3, rng, 16)  # an estimator that misses the faint multipoles
    noise = lambda: 0.02 * truth * rng.standard_normal(truth.shape)
    for s in (1, 2, 3):
        for name, p in (("blind_stored", blind), ("random_stored", truth + noise())):
            np.savez(tmp_path / "networks" / f"t2_{name}_fsky1_noise0_seed{s}_pred.npz", test_pred=p, test_true=truth)
    np.savez(tmp_path / "networks" / "t2_blind_long_fsky1_noise0_seed1_pred.npz", test_pred=blind, test_true=truth)
    run_main(error_origin, "--test_sets", tmp_path, "--results", tmp_path)
    r = json.loads((tmp_path / "error_origin.json").read_text())["network"]
    assert r["blind_stored"]["noise"]["3"] > 0.9 > 0.7 > r["blind_stored"]["exact"] and r["blind_stored"]["seeds"] > 0.999
    assert r["blind_long"]["seeds"] is None and r["blind_long"]["exact"] == pytest.approx(r["blind_stored"]["exact"])
    assert max(abs(v) for v in (*r["random_stored"]["noise"].values(), r["random_stored"]["seeds"])) < 0.2
