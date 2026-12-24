"""Tests of the scripts behind the numbers of the paper (results_v5).

The scripts run end to end on small synthetic test sets in the layout of the
archived ones.  Their maps come from the original healpy generators, not from
``harmonic_basis``, so generator and estimators are independent.  The
pseudo-spectrum tests need NaMaster and are in test_pseudo_spectra.py.
"""

import fcntl
import functools
import json
import re
import sys

import h5py
import healpy as hp
import numpy as np
import pytest

from torch_harmonics_healpix.data_generation import generate_map
from torch_harmonics_healpix.data_generation_test2 import (
    add_test_noise,
    create_sky_mask,
    generate_polarization_map,
)
from torch_harmonics_healpix.harmonic_basis import scalar_basis, spin2_basis

from .script_loader import load_script, run_main

FSKY = 0.05


@pytest.fixture(scope="module")
def exact():
    return load_script("exact_posterior")


@pytest.fixture(scope="module")
def controls():
    mod = load_script("train_controls")
    mod.spin2_basis = functools.lru_cache(mod.spin2_basis)  # built once, not once per run
    return mod


@pytest.fixture(scope="module")
def test_sets(tmp_path_factory):
    """A few maps per test, with the file names and datasets of the archive."""
    root, rng = tmp_path_factory.mktemp("test_sets"), np.random.default_rng(5)
    lab = rng.uniform(5, 20, 24)
    with h5py.File(root / "test1_cnn_noise5.h5", "w") as h:
        h["maps"] = np.array([generate_map(p, 16, 47, 5, 5.0, rng) for p in lab], float)
        h["ell_p"] = lab
    lab = rng.uniform(5, 20, (80, 2))
    maps = np.array([generate_polarization_map(e, b, 16, 47, 5, 0.0, rng) for e, b in lab], float)
    for f in (FSKY, 1.0):
        with h5py.File(root / f"test2_cnn_fsky{f}.h5", "w") as h:
            h["maps"], h["ell_ep_bp"] = maps, lab
            h["mask"] = create_sky_mask(f, 16, np.random.default_rng(0)).astype(np.float32)
    # toy tau spectra: an amplitude tau^2 at low l on top of a fixed spectrum, and faint B modes
    from astropy.io import fits
    ell, tau = np.arange(48), rng.uniform(0.03, 0.08, 300)
    cl = np.where(ell > 1, 1e-3 / np.maximum(ell, 1.0) ** 2 + (tau[:, None] / 0.05) ** 2 * np.exp(-ell / 4), 0)
    bb = np.where(ell > 1, 1e-4 / np.maximum(ell, 1.0), 0) * (tau[:, None] / 0.05) ** 2
    idx = rng.integers(0, len(tau), 60)
    zero = np.zeros(48)
    with h5py.File(root / "test3_cnn.h5", "w") as h:
        h["maps"] = np.array([hp.synfast([zero, cl[i], bb[i], zero], 16, lmax=47, new=True)[1:] for i in idx])
        h["tau_spectrum_index"] = np.stack([tau[idx], idx], 1)
        h["mask"] = np.ones(3072, np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(tau, name="TAU_VALUES"), fits.ImageHDU(cl, name="CL_EE"),
                  fits.ImageHDU(bb, name="CL_BB")]).writeto(root / "test3_tau_grid.fits")
    return root


# ---------------------------------------------------------------- noise shared by all estimators

def test_added_noise_is_reproducible_and_has_the_requested_rms():
    x = np.zeros((20, 2, 3072))
    a, b = add_test_noise(x, 5.0), add_test_noise(x.astype(np.float32), 5.0)
    assert np.allclose(a, b)
    assert a.std() == pytest.approx(5, rel=0.01)
    assert add_test_noise(x, 0.0) is x


# ---------------------------------------------------------------- exact posterior

def test_likelihood_matches_scipy(exact):
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 9))
    S, X = A @ A.T, rng.standard_normal((6, 4))
    ref = multivariate_normal(np.zeros(6), S).logpdf(X.T)
    assert np.allclose(exact.lnl_nodes(S, X) - 3 * np.log(2 * np.pi), ref)


def test_chebyshev_interpolation(exact):
    x, nod = exact.nodes(12)
    g = np.linspace(5, 20, 50)
    assert np.allclose(exact.interp(x, g) @ np.exp(nod / 10), np.exp(g / 10), atol=1e-9)


def test_posterior_summary_of_a_known_density(exact):
    g = np.linspace(5, 20, 3001)
    m, sd, med = exact.summarize(3.0 * np.exp(-(g - 12) ** 2 / 2), g)
    assert (m, sd) == (pytest.approx(12, abs=1e-6), pytest.approx(1, abs=1e-3))
    # median of P / g minimizes the expected fractional error
    P = np.exp(-(g - 12) ** 2 / 2)
    cost = [np.sum(P * np.abs(t - g) / g) for t in g]
    assert med == pytest.approx(g[np.argmin(cost)], abs=0.01)


@pytest.mark.parametrize("noise,limit", [(1, 6.0), (5, 25.0)])
def test_exact_posterior_is_calibrated_on_the_cut_sky(exact, test_sets, tmp_path, noise, limit):
    run_main(exact, "--test", 2, "--f_sky", FSKY, "--noise", noise, "--K", 14,
             "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / f"exact_t2_fsky{FSKY}_noise{noise}_K14_reg0.0001.npz")
    pull = (z["mean"] - z["truth"]) / z["sd"]
    assert abs(pull.mean()) < 0.3  # 160 estimates: standard error 0.08
    assert 0.8 < pull.std() < 1.2  # standard error 0.06
    assert (100 * np.abs(z["mean"] / z["truth"] - 1)).mean() < limit


def test_exact_posterior_full_sky_matches_the_harmonic_route(exact, test_sets, tmp_path):
    """On the full sky the same posterior follows from least-squares a_lm, without a pixel covariance.

    The a_lm have covariance diag(C_l) + sigma^2 (Y^T Y)^-1.  The second term is not
    proportional to the identity: pixelization raises the noise at l > 30.
    """
    run_main(exact, "--test", 1, "--noise", 5, "--K", 10, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "exact_t1_fsky1_noise5_K10_reg0.0001.npz")
    with h5py.File(test_sets / "test1_cnn_noise5.h5") as h:
        d = h["maps"][:].T
    ell, Y = scalar_basis(16, 47)
    N = np.linalg.inv(Y.T @ Y)
    alm = N @ (Y.T @ d)
    x, nod = exact.nodes(10)
    lnl = np.array([exact.lnl_nodes(np.diag(exact.peak(ell, p)) + 25 * N, alm) for p in nod])
    g = np.linspace(5, 20, 3001)
    G = exact.interp(x, g) @ lnl
    P = np.exp(G - G.max(0))
    assert np.allclose((g @ P) / P.sum(0), z["mean"][:, 0], atol=2e-3)


def test_exact_posterior_tau(exact, test_sets, tmp_path):
    run_main(exact, "--test", 3, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "exact_t3_fsky1_noise0_K20_reg0.0001.npz")
    pull = (z["mean"] - z["truth"]) / z["sd"]
    assert abs(pull.mean()) < 0.5 and 0.7 < pull.std() < 1.35
    # the same posterior from the two spectra; without the B modes it would be different
    from astropy.io import fits
    with fits.open(test_sets / "test3_tau_grid.fits") as h:
        tau, spectra = h["TAU_VALUES"].data, [h[k].data[:, 2:].astype(float) for k in ("CL_EE", "CL_BB")]
    with h5py.File(test_sets / "test3_cnn.h5") as h:
        d = h["maps"][:].reshape(60, -1).T
    ell, *Y = spin2_basis(16, 47)
    alm = np.split(np.linalg.solve(np.hstack(Y).T @ np.hstack(Y), np.hstack(Y).T @ d), 2)
    cl = np.array([[(a[ell == q] ** 2).mean(0) for q in range(2, 48)] for a in alm]).transpose(2, 0, 1)
    o, nu = np.argsort(tau), 2 * np.arange(2, 48) + 1
    lnl = [-0.5 * ((nu * cl[:, k]) @ (1 / s[o]).T + np.log(s[o]) @ nu) for k, s in enumerate(spectra)]
    w = np.gradient(tau[o])

    def mean(q):
        p = np.exp(q - q.max(1, keepdims=True)) * w
        return (p @ tau[o]) / p.sum(1)

    away = lambda q: np.sqrt((((mean(q) - z["mean"][:, 0]) / z["sd"][:, 0]) ** 2).mean())
    both, without_b = away(lnl[0] + lnl[1]), away(lnl[0])
    assert both < 1e-6 and without_b > 0.2, (both, without_b)


# ---------------------------------------------------------------- training campaign

@pytest.mark.parametrize("noise", [0, 5])
def test_simulator_reproduces_the_input_spectra(controls, noise):
    import torch
    sim = controls.Simulator(2, noise, 1.0, None, torch.device("cpu"))
    n = 300
    lab = torch.tensor([[8.0, 15.0]]).repeat(n, 1)
    x = sim.maps(lab, None, torch.Generator().manual_seed(1)).numpy()
    q = np.arange(48)
    cl = np.mean([hp.anafast([0 * m[0], *m], lmax=40, iter=3)[1:3] for m in x], 0)
    for k, p in enumerate((8, 15)):
        want = np.exp(-(q - p) ** 2 / 50) + 1e-5 + noise**2 * hp.nside2pixarea(16)
        use = slice(p - 5, p + 6)
        sigma = np.sqrt(2 / (2 * q + 1) / n)
        assert np.all(np.abs(cl[k][use] / want[use] - 1) < 5 * sigma[use] + 0.01)
    # total variance per pixel: signal plus white noise
    signal = sum(((2 * q + 1) * (np.exp(-(q - p) ** 2 / 50) + 1e-5))[2:].sum() for p in (8, 15)) / (8 * np.pi)
    assert (x**2).mean() == pytest.approx(signal + noise**2, rel=0.02)


def test_simulated_and_archived_tau_maps_have_the_same_spectra(controls, test_sets):
    """The archived maps contain faint B modes; training maps without them bias the networks."""
    import torch
    sim = controls.Simulator(3, 0, 1.0, test_sets / "test3_tau_grid.fits", torch.device("cpu"))
    with h5py.File(test_sets / "test3_cnn.h5") as h:
        x, idx = torch.tensor(h["maps"][:], dtype=torch.float32), h["tau_spectrum_index"][:, 1].astype(int)
    f, n = controls.PseudoClMLP(sim, 1).features, 5
    y = torch.cat([sim.maps(None, idx, torch.Generator().manual_seed(s)) for s in range(n)])
    a, b = f(x).numpy(), f(y).numpy().reshape(n, len(x), -1)
    z = (a - b.mean(0)).mean(0) / (b.std(0, ddof=1).mean(0) * ((1 + 1 / n) / len(x)) ** 0.5)
    assert np.abs(z).max() < 5 and z.std() < 1.5


@pytest.mark.parametrize("which", [("--test", 3), ("--test", 1, "--noise", 5)])
def test_training_refuses_a_simulator_that_differs_from_the_archive(controls, test_sets, tmp_path, monkeypatch, which):
    """A wrong simulator must stop the run before the training, not appear in the results."""
    make = controls.Simulator.maps

    def wrong(self, lab, idx, gen):
        if self.test == 3:
            self.cl_modes = [self.cl_modes[0], 0 * self.cl_modes[1]]  # no B modes
        else:
            self.noise = 3.5  # instead of 5
        return make(self, lab, idx, gen)

    args = (*which, "--arch", "mlpcl", "--regime", "fixed", "--n_train", 64, "--n_val", 32, "--max_epochs", 1,
            "--test_sets", test_sets)
    run_main(controls, *args, "--outdir", tmp_path / "good")
    with open(next((tmp_path / "good").glob("t*.json"))) as h:
        r = json.load(h)
    assert r["archive_deviation"] < 6 and re.fullmatch(r"[0-9a-f]{40}\+?|unknown", r["code_version"])
    monkeypatch.setattr(controls.Simulator, "maps", wrong)
    with pytest.raises(RuntimeError, match="differ from the archived"):
        run_main(controls, *args, "--outdir", tmp_path / "bad")
    assert not list((tmp_path / "bad").glob("*_pred.npz"))


@pytest.mark.parametrize("test,noise,f_sky,name,key", [
    (1, 5, 1.0, "test1_cnn_noise5.h5", "ell_p"), (2, 0, FSKY, f"test2_cnn_fsky{FSKY}.h5", "ell_ep_bp"),
    (2, 5, FSKY, f"test2_cnn_fsky{FSKY}.h5", "ell_ep_bp"), (3, 0, 1.0, "test3_cnn.h5", "tau_spectrum_index")])
def test_archived_maps_are_read_with_their_own_labels(controls, test_sets, test, noise, f_sky, name, key):
    """E before B, map by map, masked, and with the noise that all the estimators share."""
    import torch
    sim = controls.Simulator(test, noise, f_sky, test_sets / "test3_tau_grid.fits", torch.device("cpu"))
    x, lab = controls.load_test(sim, test, noise, f_sky, test_sets)
    with h5py.File(test_sets / name) as h:
        maps, want = h["maps"][:].astype(np.float32), h[key][:]
    want = want[:, :1] if test == 3 else want.reshape(len(maps), -1)
    assert lab.shape == (len(maps), 2 if test == 2 else 1) and np.array_equal(lab, want)
    if test == 2:
        maps = add_test_noise(maps, noise) * create_sky_mask(f_sky, 16, np.random.default_rng(0))
    assert np.allclose(x.numpy(), maps.reshape(x.shape), atol=1e-5)


def test_simulator_applies_the_shared_mask(controls):
    import torch
    sim = controls.Simulator(2, 5, FSKY, None, torch.device("cpu"))
    x = sim.maps(torch.tensor([[8.0, 15.0]]), None, torch.Generator().manual_seed(1)).numpy()
    m = create_sky_mask(FSKY, 16, np.random.default_rng(0)) > 0
    assert np.all(x[..., ~m] == 0) and np.all(x[..., m] != 0)


def test_regression_features_are_the_pseudo_spectra(controls):
    import torch
    sim = controls.Simulator(2, 0, FSKY, None, torch.device("cpu"))
    x = sim.maps(torch.tensor([[8.0, 15.0]]), None, torch.Generator().manual_seed(1))
    f = controls.PseudoClMLP(sim, 2).features(x)[0].numpy()
    m = x[0].numpy().astype(float)
    ee, bb = hp.anafast([0 * m[0], *m], lmax=47, iter=0)[1:3]
    assert np.allclose(f[:46], np.log(ee[2:]), atol=1e-3)
    assert np.allclose(f[46:92], np.log(bb[2:]), atol=1e-3)
    assert np.all(np.abs(f[92:]) <= 1 + 1e-5)


def test_seeds_give_different_training_and_validation_labels(controls):
    import torch
    sim = controls.Simulator(2, 0, 1.0, None, torch.device("cpu"))
    lab = [sim.labels(500, np.random.default_rng(s))[1] for s in (42, 123, 777, 1234)]
    assert len(np.unique(np.concatenate(lab).ravel())) == 4000


SMALL = ("--n_train", 96, "--n_val", 32, "--f_sky", FSKY, "--test", 2)


@pytest.mark.parametrize("regime,draws", [("fixed", 1), ("fresh", 3)])
def test_data_regimes(controls, test_sets, tmp_path, monkeypatch, regime, draws):
    """'fixed' draws the training maps once, 'fresh' once per epoch, with the same labels."""
    calls, maps = [], controls.Simulator.maps
    monkeypatch.setattr(controls.Simulator, "maps",
                        lambda self, lab, idx, gen: calls.append((lab.clone(), maps(self, lab, idx, gen))) or calls[-1][1])
    run_main(controls, *SMALL, "--arch", "nnhealpix", "--regime", regime, "--max_epochs", 3,
             "--test_sets", test_sets, "--outdir", tmp_path)
    train = [c for c in calls if len(c[0]) == 96]
    assert len(train) == draws
    assert all((c[0] == train[0][0]).all() for c in train)
    assert all(not (c[1] == train[0][1]).all() for c in train[1:])
    with open(tmp_path / f"t2_nnhealpix_{regime}_fsky0.05_noise0_seed42.json") as h:
        r = json.load(h)
    assert r["epochs"] == 3 and r["distinct_maps"] == 96 * draws


def test_every_architecture_trains_and_stores_consistent_results(controls, test_sets, tmp_path):
    for arch in controls.ARCHS:
        run_main(controls, *SMALL, "--arch", arch, "--regime", "fixed", "--noise", 1, "--max_epochs", 1,
                 "--test_sets", test_sets, "--outdir", tmp_path)
        tag = f"t2_{arch}_fixed_fsky0.05_noise1_seed42"
        z = np.load(tmp_path / f"{tag}_pred.npz")
        with open(tmp_path / f"{tag}.json") as h:
            r = json.load(h)
        assert np.allclose(r["test_pct"], (100 * np.abs(z["test_pred"] / z["test_true"] - 1)).mean(0), rtol=1e-5)
        assert r["best_val_pct"] == pytest.approx(
            (100 * np.abs(z["val_pred"] / z["val_true"] - 1)).mean(), rel=1e-4)
        assert not (tmp_path / f"ckpt_{tag}.pt").exists()


def test_predictions_come_from_the_best_epoch(controls, test_sets, tmp_path, monkeypatch):
    """Training is made to diverge after the first epoch; the stored network must be the first one."""
    class Diverge:
        def __init__(self, opt, **_):
            self.opt = opt

        def step(self, _):
            self.opt.param_groups[0]["lr"] = 10.0

        def state_dict(self):
            return {}

    monkeypatch.setattr(controls.torch.optim.lr_scheduler, "ReduceLROnPlateau", Diverge)
    run_main(controls, "--test", 1, "--noise", 5, "--arch", "mlpcl", "--regime", "fixed", "--n_train", 2000,
             "--n_val", 200, "--max_epochs", 3, "--test_sets", test_sets, "--outdir", tmp_path)
    tag = "t1_mlpcl_fixed_fsky1_noise5_seed42"
    with open(tmp_path / f"{tag}.json") as h:
        r = json.load(h)
    z, val = np.load(tmp_path / f"{tag}_pred.npz"), [q[2] for q in r["history"]]
    assert val[0] < min(val[1:])
    assert (100 * np.abs(z["val_pred"] / z["val_true"] - 1)).mean() == pytest.approx(val[0], rel=1e-4)


def test_interrupted_run_resumes_and_locked_run_is_skipped(controls, test_sets, tmp_path, monkeypatch, capsys):
    args = (*SMALL, "--arch", "nnhealpix", "--regime", "fixed", "--max_epochs", 4,
            "--test_sets", test_sets, "--outdir", tmp_path)
    tag, replace, n = "t2_nnhealpix_fixed_fsky0.05_noise0_seed42", controls.os.replace, []

    def stop_in_epoch_3(src, dst):
        n.append(1)
        if len(n) == 3:
            raise KeyboardInterrupt
        replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(controls.os, "replace", stop_in_epoch_3)
        try:
            run_main(controls, *args)
        except KeyboardInterrupt:
            pass
    assert (tmp_path / f"ckpt_{tag}.pt").exists()
    with open(tmp_path / f"lock_{tag}", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_main(controls, *args)
        assert "running elsewhere" in capsys.readouterr().out
        assert not (tmp_path / f"{tag}.json").exists()
    run_main(controls, *args)
    assert "resumed at epoch 3" in capsys.readouterr().out
    with open(tmp_path / f"{tag}.json") as h:
        assert [q[0] for q in json.load(h)["history"]] == [1, 2, 3, 4]
    run_main(controls, *args)
    assert "done already" in capsys.readouterr().out


def test_spectrum_regression_learns(controls, test_sets, tmp_path):
    run_main(controls, "--test", 1, "--noise", 5, "--arch", "mlpcl", "--regime", "fixed", "--n_train", 6000,
             "--n_val", 500, "--max_epochs", 5, "--test_sets", test_sets, "--outdir", tmp_path)
    with open(tmp_path / "t1_mlpcl_fixed_fsky1_noise5_seed42.json") as h:
        assert json.load(h)["best_val_pct"] < 12  # always answering 12.5 gives 37


def test_tau_is_learned_in_physical_units(controls, test_sets, tmp_path):
    """The networks see a standardized tau; the stored predictions must be tau itself."""
    run_main(controls, "--test", 3, "--arch", "mlpcl", "--regime", "fixed", "--n_train", 3000,
             "--n_val", 300, "--max_epochs", 4, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "t3_mlpcl_fixed_fsky1_noise0_seed42_pred.npz")
    for k in ("val", "test"):
        p, t = z[k + "_pred"][:, 0], z[k + "_true"][:, 0]
        assert np.abs(p / t - 1).mean() < 0.15 and np.corrcoef(p, t)[0, 1] > 0.8  # always answering 0.055 gives 0.25


def test_runs_that_left_the_campaign_are_skipped(controls, test_sets, tmp_path, capsys):
    args = ("--test", 1, "--arch", "mlpcl", "--regime", "fixed", "--noise", 5, "--n_train", 64, "--n_val", 32, "--max_epochs", 1,
            "--test_sets", test_sets, "--outdir", tmp_path)
    plan, name = tmp_path / "campaign.txt", "t1_mlpcl_fixed_fsky1_noise5_seed42"
    plan.write_text(name.replace("42", "123") + "\n")
    run_main(controls, *args)
    assert "not in the campaign" in capsys.readouterr().out and [f.name for f in tmp_path.glob("*t1_*")] == []
    plan.write_text(plan.read_text() + name + "\n")
    run_main(controls, *args)
    assert (tmp_path / f"{name}.json").exists()


def test_campaign_lists(controls):
    cfg = load_script("config_list")
    lines = [" ".join(q) for part in (cfg.gpu(), cfg.cpu(), cfg.mlp()) for q in part]
    assert len(lines) == len(set(lines)) == 192 / 3
    runs = [q for part in (cfg.gpu(), cfg.cpu(), cfg.mlp()) for block in part for q in block]
    assert len(set(runs)) == 192
    assert {re.search(r"--arch (\w+)", q)[1] for q in runs} == set(controls.ARCHS)
    named = [q for block in cfg.names() for q in block]
    assert len(set(named)) == 192 and "t2_spin2_fixed_fsky0.1_noise5_seed777" in named


# ---------------------------------------------------------------- summary, dynamic range, released weights

def test_summary_statistics(tmp_path, monkeypatch):
    mod = load_script("summarize_v5")
    for d in ("pred", "exact", "nmt"):
        (tmp_path / d).mkdir()
    true = np.random.default_rng(0).uniform(5, 20, (200, 2))
    tag = "fsky1_noise0"
    np.savez(tmp_path / "exact" / f"exact_t2_{tag}_K24_reg0.0001.npz", truth=true, mean=true * 1.01,
             med=true * 1.01, sd=0.01 * true)
    np.savez(tmp_path / "exact" / f"exact_t2_{tag}_K32_reg0.0001.npz", truth=true, mean=true * 0.98,
             med=true * 0.985, sd=0.02 * true)
    for seed, f in ((1, 1.03), (2, 1.05)):
        np.savez(tmp_path / "pred" / f"t2_nnhealpix_fixed_{tag}_seed{seed}_pred.npz", test_pred=true * f, test_true=true)
    monkeypatch.setattr(mod, "ROOT", str(tmp_path))
    mod.main()
    with open(tmp_path / "summary.json") as h:
        s = json.load(h)
    e, d = s["exact"][f"t2_{tag}"], s["net"][f"t2_{tag}"]["nnhealpix_fixed"]
    assert (e["K"], e["err"]) == (32, pytest.approx(2))  # the finest interpolation is used
    assert d["err"] == pytest.approx(4) and d["seed"] == pytest.approx(2**0.5) and d["n_seeds"] == 2
    assert d["bias"] == pytest.approx(4) and d["vs_exact"] == pytest.approx(2)
    assert s["paired"][f"t2_{tag}"]["nnhealpix_fixed/exact"] == pytest.approx([2, 2, 2])
    assert s["extra"]["MedianDiff"] == "0.50"


def test_mismatched_validation_and_test_maps_are_flagged():
    pull = load_script("summarize_v5").val_test_pull
    rng = np.random.default_rng(0)
    true = rng.uniform(5, 20, (4000, 1))
    v = lambda s: true * (1 + s * rng.standard_normal(true.shape))
    same = pull(dict(val_pred=v(0.03), val_true=true, test_pred=v(0.03)[:1000], test_true=true[:1000]))
    worse = pull(dict(val_pred=v(0.03), val_true=true, test_pred=v(0.04)[:1000], test_true=true[:1000]))
    assert abs(same) < 4 < worse


def test_quoted_fit_is_the_finest_valid_one_of_the_same_configuration():
    fit = load_script("summarize_v5").final_fits
    v = lambda err, pull: dict(calibrated=err, v4b=40.0, pull_std=[1.1, pull])
    r = fit({"fsky0.1_K8_apo5_coupled": v(5.0, 1.3), "fsky0.1_K20_apo5_coupled": v(4.5, 1.2),
             "fsky0.1_K24_apo5_coupled": v(9.0, 1e18), "fsky0.1_K30_apo5": v(8.0, 1.0),
             "fsky0.1_K30_apo5_nopurify_coupled": v(3.0, 1.0), "fsky0.1_noise5_K16_apo5_coupled": v(9.4, 1.2)})
    assert set(r) == {"t2_fsky0.1_noise0", "t2_fsky0.1_noise5"}
    a = r["t2_fsky0.1_noise0"]
    assert (a["K"], a["err"], a["change"]) == (20, 4.5, -0.5)
    assert r["t2_fsky0.1_noise5"]["err"] == 9.4 and r["t2_fsky0.1_noise5"]["change"] is None


def test_dynamic_range():
    mod = load_script("dynamic_range")
    # agrees with the exact pixel posterior of Test 1 at sigma_n = 5 (2.36%), and noise only hurts
    e = [mod.error(s, n=1500)[0] for s in (0, 1, 5)]
    assert e[2] == pytest.approx(2.36, rel=0.1) and e[0] < e[1] < e[2]
    # Fisher information against a numerical derivative of ln C_l
    f = mod.nm / 2 * ((np.log(mod.cl(12.51)) - np.log(mod.cl(12.49)))[:, 0] / 0.02) ** 2
    low = mod.cl(12.5)[:, 0] < 1e-2
    assert mod.fisher_share(12.5)["0.01"] == pytest.approx(f[low].sum() / f.sum(), rel=1e-3)


def test_reevaluation_of_released_weights(test_sets, tmp_path):
    import torch
    from torch_harmonics_healpix.models.spectral_cnn import SpectralCNN
    mod = load_script("eval_v4b_weights")
    net = SpectralCNN(in_channels=3, out_channels=2, nside=16, hidden_channels=32, num_blocks=4, inpaint=True).eval()
    torch.save(net.state_dict(), tmp_path / f"test2_v4b_fsky{FSKY}_seed1.pt")
    (tmp_path / f"test2_v4b_fsky{FSKY}_seed1.json").write_text('{"ep_pct_error": 1, "bp_pct_error": 1}')
    run_main(mod, "--weights", tmp_path, "--test_sets", test_sets, "--outdir", tmp_path / "out")
    z = np.load(tmp_path / "out" / f"t2_spectral_v4b_fsky{FSKY}_noise0_seed1_pred.npz")
    with h5py.File(test_sets / f"test2_cnn_fsky{FSKY}.h5") as h:
        m, x = h["mask"][:], h["maps"][:3]
    x = torch.tensor(np.concatenate([x * m, np.tile(m, (3, 1, 1))], 1), dtype=torch.float32)
    with torch.no_grad():
        assert np.allclose(net(x).numpy(), z["test_pred"][:3], atol=1e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
