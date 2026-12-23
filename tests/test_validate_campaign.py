"""The validator must accept a correct campaign and reject every planted mistake.

Each planted mistake is one that could really happen: a wrong spectrum, a lost B mode,
shuffled labels, a leaked answer, a run with other settings, a copied file.  Good maps
come from healpy, so the validator is also tested against an independent generator.
"""

import json
import shutil

import healpy as hp
import numpy as np
import pytest

from torch_harmonics_healpix.data_generation import generate_map
from torch_harmonics_healpix.data_generation_test2 import generate_polarization_map

from .script_loader import load_script

N = 250


@pytest.fixture(scope="module")
def mod():
    return load_script("validate_campaign")


@pytest.fixture(scope="module")
def pol(mod):
    """Harmonic analysis, Q/U maps, and labels."""
    rng = np.random.default_rng(1)
    lab = rng.uniform(5, 20, (N, 2))
    return mod.Harmonics(True), np.array([generate_polarization_map(e, b, rng=rng) for e, b in lab], float), lab


@pytest.fixture(scope="module")
def scalar(mod):
    rng = np.random.default_rng(2)
    lab = rng.uniform(5, 20, (N, 1))
    return mod.Harmonics(False), np.array([generate_map(p, noise_std=5.0, rng=rng) for p in lab[:, 0]], float), lab


def failures(mod, harm, maps, lab, sigma=0.0, test=2, cl=None):
    rep = mod.Report()
    mod.check_maps(rep, "x", harm, maps, mod.expected(harm, test, lab) if cl is None else cl, sigma)
    return rep.failed


def test_correct_maps_pass(mod, pol, scalar):
    assert failures(mod, *pol) == []
    assert failures(mod, *scalar, sigma=5.0, test=1) == []
    noise = np.random.default_rng(3).standard_normal(pol[1].shape)
    assert failures(mod, pol[0], pol[1] + 2 * noise, pol[2], sigma=2.0) == []


@pytest.mark.parametrize("test,sigma", [(1, 0), (1, 5), (2, 0), (2, 5)])
def test_training_simulator_passes_the_same_check(mod, pol, scalar, test, sigma):
    """Every multipole counts, including the faint tail that carries most of the information without noise."""
    import torch
    controls = load_script("train_controls")
    controls.scalar_basis, controls.spin2_basis = mod.scalar_basis, mod.spin2_basis  # already built
    harm = pol[0] if test == 2 else scalar[0]
    sim = controls.Simulator(test, sigma, 1.0, None, torch.device("cpu"))
    lab = sim.labels(N, np.random.default_rng(6))[1].astype(np.float32)
    x = sim.maps(torch.from_numpy(lab), None, torch.Generator().manual_seed(6)).numpy()
    assert failures(mod, harm, x, lab.astype(float), sigma=sigma, test=test) == []


MAP_MISTAKES = {
    "amplitude 1% high": lambda x, lab: (1.01 * x, lab),
    "sign of U (COSMO or IAU)": lambda x, lab: (x * np.array([1, -1])[None, :, None], lab),
    "Q and U exchanged": lambda x, lab: (x[:, ::-1], lab),
    "E and B labels exchanged": lambda x, lab: (x, lab[:, ::-1]),
    "labels of the next map": lambda x, lab: (x, np.roll(lab, 1, 0)),
    "labels off by 0.1": lambda x, lab: (x, lab + 0.1),
    "nested ordering": lambda x, lab: (x[..., hp.nest2ring(16, np.arange(3072))], lab),
    "a masked map": lambda x, lab: (np.where(np.arange(3072) < 100, 0, x), lab),
    "one map twice": lambda x, lab: (np.concatenate([x[:-1], x[:1]]), np.concatenate([lab[:-1], lab[:1]])),
    "forgotten noise": lambda x, lab: (x + 0.05 * np.random.default_rng(0).standard_normal(x.shape), lab),
    "smoothed": lambda x, lab: (np.array([hp.smoothing([m[0] * 0, *m], fwhm=0.01, pol=True)[1:] for m in x]), lab),
}


@pytest.mark.parametrize("mistake", MAP_MISTAKES)
def test_wrong_maps_are_rejected(mod, pol, mistake):
    harm, x, lab = pol
    x, lab = MAP_MISTAKES[mistake](x, lab)
    assert failures(mod, harm, x, lab)


@pytest.mark.parametrize("width,floor", [(5.05, 1e-5), (5.0, 2e-5), (5.0, 0)])
def test_wrong_spectra_are_rejected(mod, pol, width, floor):
    harm, x, lab = pol
    cl = np.exp(-0.5 * ((harm.ell[:, None] - lab[:, harm.field].T) / width) ** 2) + floor + 1e-12
    assert failures(mod, harm, x, lab, cl=cl)


@pytest.mark.parametrize("sigma", [4.9, 5.1])
def test_wrong_noise_is_rejected(mod, scalar, sigma):
    assert failures(mod, *scalar, sigma=sigma, test=1)


def test_missing_b_modes_are_rejected(mod, pol):
    """The mistake found on 23 December 2026: training maps of Test 3 without the lensing B modes."""
    harm, rng = pol[0], np.random.default_rng(5)
    ell = np.arange(48)
    spectra = np.array([[np.where(ell > 1, 1e-2 / np.maximum(ell, 1.0) ** 2, 0)], [np.where(ell > 1, 1e-7, 0)]])
    zero, idx = np.zeros(48), np.zeros(N, int)
    make = lambda bb: np.array([hp.synfast([zero, spectra[0, 0], bb, zero], 16, lmax=47, new=True)[1:] for _ in idx])
    np.random.seed(int(rng.integers(2**31)))
    cl = mod.expected(harm, 3, idx, spectra)
    assert failures(mod, harm, make(spectra[1, 0]), None, cl=cl) == []
    assert failures(mod, harm, make(zero), None, cl=cl)


# ---------------------------------------------------------------- estimators and runs

CFG = "t2_fsky0.1_noise0"
RUN = "t2_nnhealpix_fresh_fsky0.1_noise0_seed"


def posterior(d, s):
    """Mean and width for data d with Gaussian errors s and a flat prior on [5, 20]."""
    from scipy.stats import norm
    a, b = (5 - d) / s, (20 - d) / s
    w, pa, pb = norm.cdf(b) - norm.cdf(a), norm.pdf(a), norm.pdf(b)
    return d + s * (pa - pb) / w, s * np.sqrt(1 + (a * pa - b * pb) / w - ((pa - pb) / w) ** 2)


@pytest.fixture(scope="module")
def campaign(mod, tmp_path_factory):
    """Two runs and an exact posterior with consistent toy numbers.

    The data are d = theta + noise with a flat prior on [5, 20]; the posterior is a
    truncated normal, so its mean and width are known.
    """
    root, rng = tmp_path_factory.mktemp("campaign"), np.random.default_rng(11)
    for d in ("pred", "runs", "exact", "nmt"):
        (root / d).mkdir()
    truth, s = rng.uniform(5, 20, (1000, 2)), 0.4
    m, sd = posterior(truth + s * rng.standard_normal(truth.shape), s)
    np.savez(root / "exact" / f"exact_{CFG}_K32_reg0.0001.npz", truth=truth, mean=m, sd=sd, med=m)
    val_true = np.random.default_rng(1234).uniform(5, 20, (10000, 2))
    for seed in (42, 123):
        loss = [12.0 / (i + 1) + 5 for i in range(30)] + [6.0] * 20
        f = lambda t: 1 + 0.05 * rng.standard_normal(t.shape)
        e = val_true + s * rng.standard_normal(val_true.shape)
        val_pred = posterior(e, s)[0] * f(val_true)
        loss[29] = float(100 * np.abs(val_pred / val_true - 1).mean())
        loss[30:] = [loss[29] + 1.0] * 20
        test_pred = m * f(m)
        np.savez(root / "pred" / f"{RUN}{seed}_pred.npz", test_pred=test_pred, test_true=truth, val_pred=val_pred, val_true=val_true)
        run = dict(mod.PROTOCOL, test=2, arch="nnhealpix", regime="fresh", f_sky=0.1, noise=0.0, seed=seed,
                   history=[[i + 1, 1.0, v] for i, v in enumerate(loss)], distinct_maps=5000000, best_val_pct=loss[29],
                   test_pct=(100 * np.abs(test_pred / truth - 1)).mean(0).tolist())
        (root / "runs" / f"{RUN}{seed}.json").write_text(json.dumps(run))
    return root


@pytest.fixture
def results(mod, campaign, tmp_path, monkeypatch):
    """A private copy of the toy campaign with its summary."""
    root = tmp_path / "results"
    shutil.copytree(campaign, root)
    s = load_script("summarize_v5")
    monkeypatch.setattr(s, "ROOT", str(root))
    s.main()
    return root


def check(mod, root, monkeypatch, tmp_path):
    truth = np.load(root / "exact" / f"exact_{CFG}_K32_reg0.0001.npz")["truth"]
    labels = truth if not (root / "labels.npy").exists() else np.load(root / "labels.npy")
    monkeypatch.setattr(mod, "archive", lambda _: iter([(CFG, 2, 0, None, labels)]))
    return mod.validate(tmp_path, root, maps=False).failed


def test_correct_campaign_passes(mod, results, monkeypatch, tmp_path):
    assert check(mod, results, monkeypatch, tmp_path) == []


def edit_pred(root, seed=42, **change):
    f = root / "pred" / f"{RUN}{seed}_pred.npz"
    z = dict(np.load(f))
    z.update({k: v(z) for k, v in change.items()})
    np.savez(f, **z)
    # keep the stored errors consistent: the mistake itself must be found, not a stale number
    j = root / "runs" / f"{RUN}{seed}.json"
    run = json.loads(j.read_text())
    run["test_pct"] = (100 * np.abs(z["test_pred"] / z["test_true"] - 1)).mean(0).tolist()
    j.write_text(json.dumps(run))


def edit_run(root, **change):
    j = root / "runs" / f"{RUN}42.json"
    run = json.loads(j.read_text())
    run.update({k: v(run) for k, v in change.items()})
    j.write_text(json.dumps(run))


def edit_exact(root, **change):
    f = root / "exact" / f"exact_{CFG}_K32_reg0.0001.npz"
    z = dict(np.load(f))
    z.update({k: v(z) for k, v in change.items()})
    np.savez(f, **z)


CAMPAIGN_MISTAKES = {
    "the answer leaked into a network": lambda r: edit_pred(r, test_pred=lambda z: z["test_true"] * 1.001),
    "half of the answer leaked": lambda r: edit_pred(r, test_pred=lambda z: 0.5 * (z["test_true"] + z["test_pred"])),
    "easier test maps than validation maps": lambda r: edit_pred(
        r, test_pred=lambda z: z["test_pred"] + 0.25 * (np.load(r / "exact" / f"exact_{CFG}_K32_reg0.0001.npz")["mean"] - z["test_pred"])),
    "test maps in another order": lambda r: edit_pred(r, test_pred=lambda z: z["test_pred"][::-1], test_true=lambda z: z["test_true"][::-1]),
    "E and B predictions exchanged": lambda r: edit_pred(r, test_pred=lambda z: z["test_pred"][:, ::-1]),
    "validation labels of another seed": lambda r: edit_pred(r, val_true=lambda z: z["val_true"][::-1], val_pred=lambda z: z["val_pred"][::-1]),
    "tested on its training labels": lambda r: np.save(r / "labels.npy", np.random.default_rng(42).uniform(5, 20, (1000, 2))),
    "one run copied over another": lambda r: shutil.copy(r / "pred" / f"{RUN}123_pred.npz", r / "pred" / f"{RUN}42_pred.npz"),
    "predictions that are not numbers": lambda r: edit_pred(r, test_pred=lambda z: np.where(z["test_pred"] > 19, np.nan, z["test_pred"])),
    "stale test error": lambda r: edit_run(r, test_pct=lambda q: [1.0, 1.0]),
    "smaller training set": lambda r: edit_run(r, n_train=lambda q: 50000),
    "other noise than the file name": lambda r: edit_run(r, noise=lambda q: 5.0),
    "stored maps counted as fresh": lambda r: edit_run(r, distinct_maps=lambda q: 100000),
    "stopped too early": lambda r: edit_run(r, history=lambda q: q["history"][:40], distinct_maps=lambda q: 4000000),
    "network of the last epoch": lambda r: edit_run(r, best_val_pct=lambda q: q["history"][-1][2]),
    "an epoch missing after a restart": lambda r: edit_run(r, history=lambda q: q["history"][:5] + q["history"][6:]),
    "posterior too narrow": lambda r: edit_exact(r, sd=lambda z: 0.8 * z["sd"]),
    "biased posterior": lambda r: edit_exact(r, mean=lambda z: z["mean"] + 0.08),
    "posterior mean pulled to the middle": lambda r: edit_exact(r, mean=lambda z: 12.5 + 0.985 * (z["mean"] - 12.5)),
    "reference that is not optimal": lambda r: edit_exact(
        r, mean=lambda z: z["mean"] + 0.4 * np.random.default_rng(0).standard_normal(z["mean"].shape), sd=lambda z: 1.4 * z["sd"]),
    "noise not shared with the reference": lambda r: edit_pred(r, test_pred=lambda z: z["test_true"] + 0.4 * np.random.default_rng(6).standard_normal((1000, 2))),
    "learning rate never lowered": lambda r: edit_run(r, history=lambda q: [[*h[:3], 1e-3] for h in q["history"]]),
    "result without its history": lambda r: (r / "runs" / f"{RUN}42.json").unlink(),
    "result missing from the summary": lambda r: shutil.copy(r / "pred" / f"{RUN}123_pred.npz", r / "pred" / "t2_nnhealpix_fixed_fsky0.1_noise0_seed42_pred.npz"),
}


@pytest.mark.parametrize("mistake", CAMPAIGN_MISTAKES)
def test_wrong_campaigns_are_rejected(mod, results, monkeypatch, tmp_path, mistake):
    CAMPAIGN_MISTAKES[mistake](results)
    assert check(mod, results, monkeypatch, tmp_path)


def test_output_of_the_real_training_script_is_accepted(mod, tmp_path, monkeypatch):
    """A complete small training, until it stops by itself, follows the protocol that the validator replays."""
    import h5py

    from .script_loader import run_main
    controls = load_script("train_controls")
    rng = np.random.default_rng(3)
    lab = rng.uniform(5, 20, 60)
    with h5py.File(tmp_path / "test1_cnn_noise5.h5", "w") as h:
        h["maps"], h["ell_p"] = np.array([generate_map(p, noise_std=5.0, rng=rng) for p in lab], float), lab
    size = dict(mod.PROTOCOL, n_train=800, n_val=100)
    run_main(controls, "--test", 1, "--noise", 5, "--arch", "mlpcl", "--regime", "fixed", "--n_train", 800,
             "--n_val", 100, "--test_sets", tmp_path, "--outdir", tmp_path)
    name = "t1_mlpcl_fixed_fsky1_noise5_seed42"
    run, z = json.loads((tmp_path / f"{name}.json").read_text()), dict(np.load(tmp_path / f"{name}_pred.npz"))
    assert 25 < run["epochs"] < 150 and min(q[3] for q in run["history"]) < 1e-4
    for size, accepted in ((size, True), (dict(size, n_train=900), False)):
        monkeypatch.setattr(mod, "PROTOCOL", size)
        rep = mod.Report()
        mod.check_run(rep, name, z, run, {"t1_fsky1_noise5": lab[:, None]}, {})
        assert (rep.failed == []) == accepted, rep.failed
    monkeypatch.setattr(mod, "PROTOCOL", dict(size, n_train=800))
    monkeypatch.setattr(mod, "STOP", 15)
    rep = mod.Report()
    mod.check_run(rep, name, z, run, {}, {})
    assert any("stopping epoch" in f for f in rep.failed)


def test_mistakes_are_found_by_the_intended_check(mod, results, monkeypatch, tmp_path):
    """A leak must violate the optimality bound, not only disagree with the summary."""
    CAMPAIGN_MISTAKES["half of the answer leaked"](results)
    assert any(f.startswith("bound: " + RUN) for f in check(mod, results, monkeypatch, tmp_path))


def test_complete_campaign_is_required_on_request(mod, results, monkeypatch, tmp_path):
    monkeypatch.setattr(mod, "archive", lambda _: iter(()))
    assert any(f.startswith("complete: missing networks") for f in mod.validate(tmp_path, results, complete=True, maps=False).failed)
