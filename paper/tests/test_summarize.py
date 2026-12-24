"""summarize.py and dynamic_range.py."""

import json

import numpy as np
import pytest

import dynamic_range
import summarize


def test_summary_statistics(tmp_path, monkeypatch):
    for d in ("networks", "exact", "nmt"):
        (tmp_path / d).mkdir()
    true = np.random.default_rng(0).uniform(5, 20, (200, 2))
    tag = "fsky1_noise0"
    np.savez(tmp_path / "exact" / f"exact_t2_{tag}_K24_reg0.0001.npz", truth=true, mean=true * 1.01,
             med=true * 1.01, sd=0.01 * true)
    np.savez(tmp_path / "exact" / f"exact_t2_{tag}_K32_reg0.0001.npz", truth=true, mean=true * 0.98,
             med=true * 0.985, sd=0.02 * true)
    for seed, f in ((1, 1.03), (2, 1.05)):
        np.savez(tmp_path / "networks" / f"t2_nnhealpix_stored_{tag}_seed{seed}_pred.npz", test_pred=true * f, test_true=true)
    # another resolution is another configuration
    np.savez(tmp_path / "exact" / f"exact_t2_{tag}_nside32_K48_reg0.0001.npz", truth=2 * true, mean=2.02 * true, med=2.02 * true, sd=true)
    np.savez(tmp_path / "networks" / f"t2_nnhealpix_stored_{tag}_nside32_seed1_pred.npz", test_pred=2.04 * true, test_true=2 * true)
    monkeypatch.setattr(summarize, "ROOT", str(tmp_path))
    summarize.main()
    with open(tmp_path / "summary.json") as h:
        s = json.load(h)
    e, d = s["exact"][f"t2_{tag}"], s["net"][f"t2_{tag}"]["nnhealpix_stored"]
    assert (e["K"], e["err"]) == (32, pytest.approx(2))  # the finest interpolation is used
    assert d["err"] == pytest.approx(4) and d["seed"] == pytest.approx(2**0.5) and d["n_seeds"] == 2
    assert d["bias"] == pytest.approx(4) and d["vs_exact"] == pytest.approx(2)
    assert s["net"][f"t2_{tag}_nside32"]["nnhealpix_stored"]["vs_exact"] == pytest.approx(2) and s["exact"][f"t2_{tag}_nside32"]["K"] == 48
    assert s["paired"][f"t2_{tag}"]["nnhealpix_stored/exact"] == pytest.approx([2, 2, 2])
    assert s["extra"]["MedianDiff"] == "0.50"


def test_mismatched_validation_and_test_maps_are_flagged():
    pull = summarize.val_test_pull
    rng = np.random.default_rng(0)
    true = rng.uniform(5, 20, (4000, 1))
    v = lambda s: true * (1 + s * rng.standard_normal(true.shape))
    same = pull(dict(val_pred=v(0.03), val_true=true, test_pred=v(0.03)[:1000], test_true=true[:1000]))
    worse = pull(dict(val_pred=v(0.03), val_true=true, test_pred=v(0.04)[:1000], test_true=true[:1000]))
    assert abs(same) < 4 < worse


def test_quoted_fit_is_the_finest_valid_one_of_the_same_configuration():
    fit = summarize.final_fits
    v = lambda err, pull: dict(calibrated=err, standard=40.0, pull_std=[1.1, pull])
    r = fit({"fsky0.1_K8_apo5_coupled": v(5.0, 1.3), "fsky0.1_K20_apo5_coupled": v(4.5, 1.2),
             "fsky0.1_K24_apo5_coupled": v(9.0, 1e18), "fsky0.1_K30_apo5": v(8.0, 1.0),
             "fsky0.1_K30_apo5_nopurify_coupled": v(3.0, 1.0), "fsky0.1_noise5_K16_apo5_coupled": v(9.4, 1.2)})
    assert set(r) == {"t2_fsky0.1_noise0", "t2_fsky0.1_noise5"}
    a = r["t2_fsky0.1_noise0"]
    assert (a["K"], a["err"], a["change"]) == (20, 4.5, -0.5)
    assert r["t2_fsky0.1_noise5"]["err"] == 9.4 and r["t2_fsky0.1_noise5"]["change"] is None


def test_error_grows_with_the_noise_that_hides_the_faint_multipoles():
    # agrees with the exact pixel posterior of Test 1 at sigma_n = 5 (2.36%), and noise only hurts
    e = [dynamic_range.error(s, n=1500)[0] for s in (0, 1, 5)]
    assert e[2] == pytest.approx(2.36, rel=0.1) and e[0] < e[1] < e[2]
    # Fisher information against a numerical derivative of ln C_l
    f = dynamic_range.nm / 2 * ((np.log(dynamic_range.cl(12.51)) - np.log(dynamic_range.cl(12.49)))[:, 0] / 0.02) ** 2
    low = dynamic_range.cl(12.5)[:, 0] < 1e-2
    assert dynamic_range.fisher_share(12.5)["0.01"] == pytest.approx(f[low].sum() / f.sum(), rel=1e-3)
