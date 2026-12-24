"""validate.py must accept correct results and reject every planted mistake.

Each planted mistake is one that could really happen: a wrong spectrum, a lost B mode,
shuffled labels, a leaked answer, a run with other settings, a copied file.  Good maps
come from healpy, so the validator is also tested against an independent generator.
"""

import json
import shutil

import healpy as hp
import numpy as np
import pytest

import summarize
import train
import validate

from helpers import run_main

N = 250


@pytest.fixture(scope="module")
def pol(polarization):
    """Harmonic analysis, Q and U maps, and parameters."""
    return validate.Harmonics(True), *polarization


@pytest.fixture(scope="module")
def noisy(scalar):
    return validate.Harmonics(False), *scalar


def failures(harm, maps, lab, sigma=0.0, test=2, cl=None):
    rep = validate.Report()
    validate.check_maps(rep, "x", harm, maps, validate.expected(harm, test, lab) if cl is None else cl, sigma)
    return rep.failed


def test_correct_maps_pass(pol, noisy):
    assert failures(*pol) == []
    assert failures(*noisy, sigma=5.0, test=1) == []
    noise = np.random.default_rng(3).standard_normal(pol[1].shape)
    assert failures(pol[0], pol[1] + 2 * noise, pol[2], sigma=2.0) == []


@pytest.mark.parametrize("test,sigma", [(1, 0), (1, 5), (2, 0), (2, 5)])
def test_training_simulator_passes_the_same_check(pol, noisy, test, sigma):
    """Every multipole counts, including the faint tail that carries most of the information without noise."""
    import torch
    sim = train.Simulator(test, sigma, 1.0, None, torch.device("cpu"))
    par = sim.parameters(N, 6).astype(np.float32).astype(float)
    x = sim.maps(par, torch.Generator().manual_seed(6)).numpy()
    assert failures((pol if test == 2 else noisy)[0], x, par, sigma=sigma, test=test) == []


def test_iterative_analysis_agrees_with_the_dense_one(test_sets):
    """It is the one used at N_side = 32; here at 8, where both are possible, on maps with peaks between 2.5 and 10."""
    import h5py
    with h5py.File(test_sets / "test2_cnn_nside8_fsky0.5.h5") as h:
        maps, lab = h["maps"][:], h["ell_ep_bp"][:]
    dense, slow = validate.Harmonics(True, 8), validate.Harmonics(True, 8, dense=False)
    a, b = dense(maps)[0], slow(maps)[0]
    assert np.array_equal(dense.ell, slow.ell) and np.abs(a - b).max() < 1e-3 * np.abs(a).max()
    assert failures(slow, maps, lab) == [] and failures(slow, maps, lab[:, ::-1]) and failures(slow, 1.02 * maps, lab)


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
def test_wrong_maps_are_rejected(pol, mistake):
    harm, x, lab = pol
    x, lab = MAP_MISTAKES[mistake](x, lab)
    assert failures(harm, x, lab)


@pytest.mark.parametrize("width,floor", [(5.05, 1e-5), (5.0, 2e-5), (5.0, 0)])
def test_wrong_spectra_are_rejected(pol, width, floor):
    harm, x, lab = pol
    cl = np.exp(-0.5 * ((harm.ell[:, None] - lab[:, harm.field].T) / width) ** 2) + floor + 1e-12
    assert failures(harm, x, lab, cl=cl)


@pytest.mark.parametrize("sigma", [4.9, 5.1])
def test_wrong_noise_is_rejected(noisy, sigma):
    assert failures(*noisy, sigma=sigma, test=1)


def test_missing_b_modes_are_rejected(pol):
    """Maps of Test 3 without the lensing B modes, which are faint."""
    harm, rng = pol[0], np.random.default_rng(5)
    ell = np.arange(48)
    spectra = np.array([[np.where(ell > 1, 1e-2 / np.maximum(ell, 1.0) ** 2, 0)], [np.where(ell > 1, 1e-7, 0)]])
    zero, idx = np.zeros(48), np.zeros(N, int)
    make = lambda bb: np.array([hp.synfast([zero, spectra[0, 0], bb, zero], 16, lmax=47, new=True)[1:] for _ in idx])
    np.random.seed(int(rng.integers(2**31)))
    cl = validate.expected(harm, 3, idx, spectra)
    assert failures(harm, make(spectra[1, 0]), None, cl=cl) == []
    assert failures(harm, make(zero), None, cl=cl)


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
def campaign(tmp_path_factory):
    """Two runs and an exact posterior with consistent toy numbers.

    The data are d = theta + noise with a flat prior on [5, 20]; the posterior is a
    truncated normal, so its mean and width are known.
    """
    root, rng = tmp_path_factory.mktemp("campaign"), np.random.default_rng(11)
    for d in ("networks", "exact", "nmt"):
        (root / d).mkdir()
    truth, s = rng.uniform(5, 20, (1000, 2)), 0.4
    settings = validate.RECIPE["nnhealpix"]
    n, steps = settings["epochs"], -(-100000 // settings["batch"])
    m, sd = posterior(truth + s * rng.standard_normal(truth.shape), s)
    np.savez(root / "exact" / f"exact_{CFG}_K32_reg0.0001.npz", truth=truth, mean=m, sd=sd, med=m)
    val_true = np.random.default_rng(1234).uniform(5, 20, (10000, 2))
    for seed in (42, 123):
        f = lambda t: 1 + 0.05 * rng.standard_normal(t.shape)
        val_pred = posterior(val_true + s * rng.standard_normal(val_true.shape), s)[0] * f(val_true)
        best = float(100 * np.abs(val_pred / val_true - 1).mean())
        loss = [best * (1 + 1 / (i + 1)) for i in range(n - 5)] + [best, *[1.01 * best] * 4]
        rates = [validate.one_cycle(i + 1, n, settings["lr"], steps) for i in range(n)]
        test_pred = m * f(m)
        np.savez(root / "networks" / f"{RUN}{seed}_pred.npz", test_pred=test_pred, test_true=truth, val_pred=val_pred, val_true=val_true)
        run = dict(settings, n_train=100000, n_val=10000, test=2, arch="nnhealpix", protocol="fresh",
                   f_sky=0.1, noise=0.0, seed=seed, history=[[i + 1, 1.0, *q] for i, q in enumerate(zip(loss, rates))],
                   maps_seen=n * 100000, val_error=best, archive_deviation=3.0,
                   test_error=(100 * np.abs(test_pred / truth - 1)).mean(0).tolist())
        (root / "networks" / f"{RUN}{seed}.json").write_text(json.dumps(run))
    return root


@pytest.fixture
def results(campaign, tmp_path, monkeypatch):
    """A private copy of the toy campaign with its summary."""
    root = tmp_path / "results"
    shutil.copytree(campaign, root)
    monkeypatch.setattr(summarize, "ROOT", str(root))
    summarize.main()
    return root


def check(root, monkeypatch, tmp_path):
    truth = np.load(root / "exact" / f"exact_{CFG}_K32_reg0.0001.npz")["truth"]
    labels = truth if not (root / "labels.npy").exists() else np.load(root / "labels.npy")
    monkeypatch.setattr(validate, "archive", lambda _: iter([(CFG, 2, 0, None, labels)]))
    return validate.validate(tmp_path, root, maps=False).failed


def test_correct_campaign_passes(results, monkeypatch, tmp_path):
    assert check(results, monkeypatch, tmp_path) == []


def test_results_without_validation_predictions_pass(results, monkeypatch, tmp_path):
    """The files of the repository contain the test predictions only."""
    for f in (results / "networks").glob("*_pred.npz"):
        z = np.load(f)
        np.savez(f, test_pred=z["test_pred"], test_true=z["test_true"])
    summarize.main()
    assert check(results, monkeypatch, tmp_path) == []


def edit_pred(root, seed=42, **change):
    f = root / "networks" / f"{RUN}{seed}_pred.npz"
    z = dict(np.load(f))
    z.update({k: v(z) for k, v in change.items()})
    np.savez(f, **z)
    # keep the stored errors consistent: the mistake itself must be found, not a stale number
    j = root / "networks" / f"{RUN}{seed}.json"
    run = json.loads(j.read_text())
    run["test_error"] = (100 * np.abs(z["test_pred"] / z["test_true"] - 1)).mean(0).tolist()
    j.write_text(json.dumps(run))


def edit_run(root, **change):
    j = root / "networks" / f"{RUN}42.json"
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
    "one run copied over another": lambda r: shutil.copy(r / "networks" / f"{RUN}123_pred.npz", r / "networks" / f"{RUN}42_pred.npz"),
    "predictions that are not numbers": lambda r: edit_pred(r, test_pred=lambda z: np.where(z["test_pred"] > 19, np.nan, z["test_pred"])),
    "stale test error": lambda r: edit_run(r, test_error=lambda q: [1.0, 1.0]),
    "smaller training set": lambda r: edit_run(r, n_train=lambda q: 50000),
    "other noise than the file name": lambda r: edit_run(r, noise=lambda q: 5.0),
    "stored maps counted as fresh": lambda r: edit_run(r, maps_seen=lambda q: 100000),
    "stopped too early": lambda r: edit_run(r, history=lambda q: q["history"][:-3], maps_seen=lambda q: q["maps_seen"] - 300000),
    "training that did not converge": lambda r: edit_run(r, history=lambda q: [*q["history"][:-3], *([*h[:2], 1.1 * q["val_error"], h[3]] for h in q["history"][-3:])]),
    "maps that differ from the archive": lambda r: edit_run(r, archive_deviation=lambda q: 8.0),
    "network of the last epoch": lambda r: edit_run(r, val_error=lambda q: q["history"][-1][2]),
    "an epoch missing after a restart": lambda r: edit_run(r, history=lambda q: q["history"][:5] + q["history"][6:]),
    "posterior too narrow": lambda r: edit_exact(r, sd=lambda z: 0.8 * z["sd"]),
    "biased posterior": lambda r: edit_exact(r, mean=lambda z: z["mean"] + 0.08),
    "posterior mean pulled to the middle": lambda r: edit_exact(r, mean=lambda z: 12.5 + 0.985 * (z["mean"] - 12.5)),
    "reference that is not optimal": lambda r: edit_exact(
        r, mean=lambda z: z["mean"] + 0.4 * np.random.default_rng(0).standard_normal(z["mean"].shape), sd=lambda z: 1.4 * z["sd"]),
    "noise not shared with the reference": lambda r: edit_pred(r, test_pred=lambda z: z["test_true"] + 0.4 * np.random.default_rng(6).standard_normal((1000, 2))),
    "constant learning rate": lambda r: edit_run(r, history=lambda q: [[*h[:3], 2e-3] for h in q["history"]]),
    "result without its history": lambda r: (r / "networks" / f"{RUN}42.json").unlink(),
    "fit interpolated on too few nodes": lambda r: (r / "input_information.json").write_text(json.dumps({"pull_std": {"cl47": [1.1, 440.0]}})),
    "result missing from the summary": lambda r: shutil.copy(r / "networks" / f"{RUN}123_pred.npz", r / "networks" / "t2_nnhealpix_stored_fsky0.1_noise0_seed42_pred.npz"),
}


@pytest.mark.parametrize("mistake", CAMPAIGN_MISTAKES)
def test_wrong_campaigns_are_rejected(results, monkeypatch, tmp_path, mistake):
    CAMPAIGN_MISTAKES[mistake](results)
    assert check(results, monkeypatch, tmp_path)


@pytest.mark.parametrize("arch,protocol", [("regression", "fresh"), ("regression", "long"), ("nnhealpix", "kt19")])
def test_output_of_the_real_training_script_is_accepted(tmp_path, scalar, test_sets, monkeypatch, arch, protocol):
    """A small training follows the protocol that the validator replays, and any other protocol is refused."""
    settings = "KT19" if protocol == "kt19" else "RECIPE"
    small = dict(epochs=12, batch=32, lr=0.0, patience=1, stop=6) if protocol == "kt19" else {arch: dict(epochs=30, batch=256, lr=2e-3)}
    monkeypatch.setattr(train, settings, small)
    run_main(train, "--test", 1, "--noise", 5, "--arch", arch, "--protocol", protocol, "--n_train", 400,
             "--n_val", 100, "--test_sets", test_sets, "--outdir", tmp_path)
    name = f"t1_{arch}_{protocol}_fsky1_noise5_seed42"
    run, z = json.loads((tmp_path / f"{name}.json").read_text()), dict(np.load(tmp_path / f"{name}_pred.npz"))
    assert len(run["history"]) == {"kt19": 7, "fresh": 30, "long": 60}[protocol]
    monkeypatch.setattr(validate, "N_VAL", 100)

    def failed(converged=False):
        rep = validate.Report()
        validate.check_run(rep, name, z, run, {"t1_fsky1_noise5": scalar[1][:24]}, {})
        return [f for f in rep.failed if f.startswith("converged") == converged]

    monkeypatch.setattr(validate, "N_TRAIN", 400)
    monkeypatch.setattr(validate, settings, small)
    assert failed() == []
    other = dict(small, stop=5) if protocol == "kt19" else {arch: dict(small[arch], epochs=31)}
    monkeypatch.setattr(validate, settings, other)
    assert any("last epoch" in f for f in failed())

    history = run["history"]
    for tail, accepted in (([1.0, 1.0, 1.1], True), ([1.1, 1.1, 1.1], False)):  # a fluctuation, and overfitting
        run["history"] = [[*q[:2], 1.0, q[3]] for q in history[:-3]] + [[*q[:2], v, q[3]] for q, v in zip(history[-3:], tail)]
        assert bool(failed(converged=True)) == (protocol != "kt19" and not accepted)


def test_learning_rates_of_the_kt19_protocol_are_those_of_pytorch():
    import torch
    val = np.abs(np.random.default_rng(0).standard_normal(60)) + np.r_[np.linspace(9, 5, 20), np.full(40, 5.0)]
    optimizer = torch.optim.Adam([torch.zeros(1)], lr=1e-3)
    schedule, rates = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.1), []
    for v in val:
        rates.append(optimizer.param_groups[0]["lr"])
        schedule.step(v)
    assert validate.plateau(val, 1e-3, 5) == pytest.approx(rates) and len(set(rates)) > 3


def test_mistakes_are_found_by_the_intended_check(results, monkeypatch, tmp_path):
    """A leak must violate the optimality bound, not only disagree with the summary."""
    CAMPAIGN_MISTAKES["half of the answer leaked"](results)
    assert any(f.startswith("bound: " + RUN) for f in check(results, monkeypatch, tmp_path))


def test_complete_campaign_is_required_on_request(results, monkeypatch, tmp_path):
    monkeypatch.setattr(validate, "archive", lambda _: iter(()))
    assert any(f.startswith("complete: missing networks") for f in validate.validate(tmp_path, results, complete=True, maps=False).failed)


def origin(tmp_path, complete=False, **change):
    """Report on small analyses of the errors, with changes to one file."""
    rng = np.random.default_rng(3)
    truth = rng.uniform(5, 20, (1000, 2))
    nets = {f"t2_{a}_fresh_fsky1_noise0_seed{s}": (truth * (1 + 0.02 * rng.standard_normal(truth.shape)), truth)
            for a in ("spectral", "nnhealpix") for s in (42, 123)}
    exact = {"t2_fsky1_noise0": {"mean": truth * 1.01, "truth": truth}}
    files = {"error_origin.json": {"exact_error": 1.0, "network": {a: {"n_seeds": 2} for a in ("spectral_fresh", "nnhealpix_fresh")}},
             "rotations.json": {a: dict(error=1.6, averaged=1.5, share=0.3, n_seeds=2) for a in ("spectral_fresh", "nnhealpix_fresh")}}
    files |= {k.replace("_json", ".json"): v(files[k.replace("_json", ".json")]) for k, v in change.items()}
    for k, v in files.items():
        if v is not None:
            (tmp_path / k).write_text(json.dumps(v))
    rep = validate.Report()
    validate.check_origin(rep, str(tmp_path), nets, exact, complete)
    return rep.failed


@pytest.mark.parametrize("change", [
    dict(error_origin_json=lambda d: dict(d, exact_error=1.1)),
    dict(error_origin_json=lambda d: dict(d, network=dict(d["network"], spectral_fresh={"n_seeds": 1}))),
    dict(rotations_json=lambda d: {"spectral_fresh": d["spectral_fresh"]}),
    dict(rotations_json=lambda d: dict(d, nnhealpix_fresh=dict(d["nnhealpix_fresh"], error=2.5))),
    dict(rotations_json=lambda d: None, complete=True),
], ids=["other reference", "missing seed", "missing network", "other networks", "missing file"])
def test_analyses_of_the_errors_belong_to_the_networks(tmp_path, change):
    (tmp_path / "good").mkdir()
    assert origin(tmp_path / "good", complete=True) == []
    assert origin(tmp_path, **change)
