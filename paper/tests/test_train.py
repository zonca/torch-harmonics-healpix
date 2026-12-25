"""train.py: the simulated maps, the protocols, and the bookkeeping of a run."""

import fcntl
import json
import os
import re
import sys
import types
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pytest
import torch

import run_list
import train
from benchmark.maps import add_test_noise, sky_mask
from benchmark.networks import SpectrumRegression

from helpers import run_main

CPU = torch.device("cpu")


def simulate(sim, parameters, seed=1):
    return sim.maps(np.asarray(parameters, float), torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- maps

def test_added_noise_is_reproducible_and_has_the_requested_rms():
    x = np.zeros((20, 2, 3072))
    a, b = add_test_noise(x, 5.0), add_test_noise(x.astype(np.float32), 5.0)
    assert np.allclose(a, b)
    assert a.std() == pytest.approx(5, rel=0.01)
    assert add_test_noise(x, 0.0) is x


@pytest.mark.parametrize("noise", [0, 5])
def test_simulated_maps_have_the_input_spectra(noise):
    n, q = 300, np.arange(48)
    x = simulate(train.Simulator(2, noise, 1.0, None, CPU), [[8.0, 15.0]] * n).numpy()
    cl = np.mean([hp.anafast([0 * m[0], *m], lmax=40, iter=3)[1:3] for m in x], 0)
    for k, p in enumerate((8, 15)):
        want = np.exp(-(q - p) ** 2 / 50) + 1e-5 + noise**2 * hp.nside2pixarea(16)
        use = slice(p - 5, p + 6)
        sigma = np.sqrt(2 / (2 * q + 1) / n)
        assert np.all(np.abs(cl[k][use] / want[use] - 1) < 5 * sigma[use] + 0.01)
    # total variance per pixel: signal plus white noise
    signal = sum(((2 * q + 1) * (np.exp(-(q - p) ** 2 / 50) + 1e-5))[2:].sum() for p in (8, 15)) / (8 * np.pi)
    assert (x**2).mean() == pytest.approx(signal + noise**2, rel=0.02)


def test_each_map_has_its_own_parameters():
    """In chunks of any size, and in the order of the parameters."""
    par = np.linspace(5, 20, 50)[:, None]
    x = train.Simulator(1, 0, 1.0, None, CPU).maps(par, torch.Generator().manual_seed(2), chunk=7).numpy()[:, 0]
    ell = np.arange(48)
    centroid = lambda cl: cl @ ell / cl.sum(1)
    d = centroid(np.array([hp.anafast(m, lmax=47) for m in x])) - centroid(np.exp(-((ell - par) ** 2) / 50))
    assert np.abs(d).max() < 3 and np.abs(d.mean()) < 0.6


def test_simulated_and_archived_tau_maps_have_the_same_spectra(test_sets):
    """Including the faint B modes."""
    sim, n = train.Simulator(3, 0, 1.0, test_sets, CPU), 5
    x, tau = train.load_test(sim, 0, 1.0, test_sets)
    f = SpectrumRegression(16, 1, 2).features
    y = torch.cat([simulate(sim, tau, s) for s in range(n)])
    a, b = f(x).numpy(), f(y).numpy().reshape(n, len(x), -1)
    z = (a - b.mean(0)).mean(0) / (b.std(0, ddof=1).mean(0) * ((1 + 1 / n) / len(x)) ** 0.5)
    assert np.abs(z).max() < 5 and z.std() < 1.5


def test_simulator_can_return_only_some_pixels():
    sim, seen = train.Simulator(2, 5, 0.05, None, CPU), sky_mask(0.05)
    par, gen = np.array([[8.0, 15.0]] * 3), lambda: torch.Generator().manual_seed(1)
    assert torch.equal(sim.maps(par, gen(), seen), sim.maps(par, gen())[..., seen])


def test_simulator_applies_the_mask():
    x = simulate(train.Simulator(2, 5, 0.05, None, CPU), [[8.0, 15.0]]).numpy()
    m = sky_mask(0.05)
    assert np.all(x[..., ~m] == 0) and np.all(x[..., m] != 0)


@pytest.mark.parametrize("test,noise,f_sky,name,key", [
    (1, 5, 1.0, "test1_cnn_noise5.h5", "ell_p"), (2, 0, 0.05, "test2_cnn_fsky0.05.h5", "ell_ep_bp"),
    (2, 5, 0.05, "test2_cnn_fsky0.05.h5", "ell_ep_bp"), (3, 0, 1.0, "test3_cnn.h5", "tau_spectrum_index"),
    (3, 0.2, 0.5, "test3_cnn.h5", "tau_spectrum_index")])
def test_archived_maps_are_read_with_their_own_parameters(test_sets, test, noise, f_sky, name, key):
    """E before B, map by map, masked, and with the noise that all the estimators share."""
    x, par = train.load_test(train.Simulator(test, noise, f_sky, test_sets, CPU), noise, f_sky, test_sets)
    with h5py.File(test_sets / name) as h:
        maps, want = h["maps"][:].astype(np.float32), h[key][:]
    want = want[:, :1] if test == 3 else want.reshape(len(maps), -1)
    assert par.shape == (len(maps), 2 if test == 2 else 1) and np.array_equal(par, want)
    if test > 1:
        maps = add_test_noise(maps, noise) * sky_mask(f_sky)
    assert np.allclose(x.numpy(), maps.reshape(x.shape), atol=1e-5)


def test_seeds_give_different_training_and_validation_parameters():
    sim = train.Simulator(2, 0, 1.0, None, CPU)
    par = [sim.parameters(500, s) for s in (*run_list.SEEDS, train.VAL_SEED)]
    assert len(np.unique(np.concatenate(par))) == 4000


@pytest.mark.parametrize("which", [("--test", 3), ("--test", 1, "--noise", 5)])
def test_a_simulator_that_differs_from_the_archive_is_refused(test_sets, tmp_path, monkeypatch, which):
    """The run must stop before the training."""
    make = train.Simulator.maps

    def wrong(self, *args, **kwargs):
        if self.test == 3:
            self.grid[:, 1] = 0  # no B modes
        else:
            self.noise = 3.5  # instead of 5
        return make(self, *args, **kwargs)

    args = (*which, "--arch", "regression", "--protocol", "stored", "--n_train", 64, "--n_val", 32, "--epochs", 1,
            "--test_sets", test_sets)
    run_main(train, *args, "--outdir", tmp_path / "good")
    r = json.loads(next((tmp_path / "good").glob("t*.json")).read_text())
    assert r["archive_deviation"] < 6 and re.fullmatch(r"[0-9a-f]{40}\+?|unknown", r["code_version"])
    monkeypatch.setattr(train.Simulator, "maps", wrong)
    with pytest.raises(RuntimeError, match="differ from the archived"):
        run_main(train, *args, "--outdir", tmp_path / "bad")
    assert not list((tmp_path / "bad").glob("*_pred.npz"))


# ---------------------------------------------------------------- training

SMALL = ("--n_train", 96, "--n_val", 32, "--f_sky", 0.05, "--test", 2)


@pytest.mark.parametrize("protocol,draws", [("stored", 1), ("kt19", 1), ("fresh", 3), ("long", 3)])
def test_protocols(test_sets, tmp_path, monkeypatch, protocol, draws):
    """'fresh' and 'long' draw the training maps at every epoch, with the same parameters; the others only once.

    On a computer with a GPU this also checks that the maps drawn once are those of the CPU.
    """
    calls, make = [], train.Simulator.maps
    monkeypatch.setattr(train.Simulator, "maps",
                        lambda self, par, gen, *a: calls.append((par.copy(), make(self, par, gen, *a))) or calls[-1][1])
    run_main(train, *SMALL, "--arch", "nnhealpix", "--protocol", protocol, "--epochs", 3,
             "--test_sets", test_sets, "--outdir", tmp_path)
    drawn = [c for c in calls if len(c[0]) == 96]
    assert len(drawn) == draws
    assert all((c[0] == drawn[0][0]).all() for c in drawn)
    assert all(not (c[1] == drawn[0][1]).all() for c in drawn[1:])
    if draws == 1:
        cpu = train.Simulator(2, 0.0, 0.05, test_sets, torch.device("cpu"))
        want = make(cpu, drawn[0][0], torch.Generator().manual_seed(42))
        assert torch.equal(drawn[0][1], want[..., sky_mask(0.05)])  # only the observed pixels are kept
    r = json.loads((tmp_path / f"t2_nnhealpix_{protocol}_fsky0.05_noise0_seed42.json").read_text())
    assert len(r["history"]) == 3 and r["maps_seen"] == 96 * draws
    settings = train.KT19 if protocol == "kt19" else train.RECIPE["nnhealpix"]
    assert (r["batch"], r["lr"]) == (settings["batch"], settings["lr"])


@pytest.mark.parametrize("arch", list(train.RECIPE))
def test_stored_results_are_consistent(test_sets, tmp_path, arch):
    """The errors are those of the stored predictions, and the stored weights reproduce these predictions."""
    size = (*SMALL, "--noise", 1) if arch not in ("spectral", "general") else ("--n_train", 64, "--n_val", 32, "--test", 1, "--noise", 5)
    run_main(train, *size, "--arch", arch, "--protocol", "stored", "--epochs", 2, "--test_sets", test_sets, "--outdir", tmp_path)
    out = next(tmp_path.glob("t*.json"))
    z, r = np.load(out.with_name(out.stem + "_pred.npz")), json.loads(out.read_text())
    assert np.allclose(r["test_error"], (100 * np.abs(z["test_pred"] / z["test_true"] - 1)).mean(0), rtol=1e-5)
    assert r["val_error"] == pytest.approx((100 * np.abs(z["val_pred"] / z["val_true"] - 1)).mean(), rel=1e-4)
    assert r["val_error"] == min(h[2] for h in r["history"])
    assert not list(tmp_path.glob("ckpt_*"))
    sim = train.Simulator(r["test"], r["noise"], r["f_sky"], test_sets, CPU)
    net = train.build(arch, r["test"], sim.mask, z["test_true"].shape[1])
    net.load_state_dict(torch.load(out.with_suffix(".pt"), weights_only=True))
    assert sum(p.numel() for p in net.parameters()) == r["weights"]
    x = train.load_test(sim, r["noise"], r["f_sky"], test_sets)[0]
    with torch.no_grad():
        y = net.eval()(net.features(x) if arch == "regression" else x).numpy()
    assert np.allclose(y * 15 / 12**0.5 + 12.5, z["test_pred"], rtol=1e-4)


@pytest.mark.parametrize("arch", ["spectral", "nnhealpix", "regression"])
def test_another_resolution(test_sets, tmp_path, arch):
    """At N_side = 8 the peaks are between 2.5 and 10; the stored network, given the archived maps, gives the stored estimates."""
    run_main(train, "--test", 2, "--f_sky", 0.5, "--nside", 8, "--arch", arch, "--protocol", "fresh", "--n_train", 64, "--n_val", 32,
             "--epochs", 1, "--test_sets", test_sets, "--outdir", tmp_path)
    out = tmp_path / f"t2_{arch}_fresh_fsky0.5_noise0_nside8_seed42"
    z, r = np.load(f"{out}_pred.npz"), json.loads(Path(f"{out}.json").read_text())
    assert r["nside"] == 8 and r["archive_deviation"] < 6  # the simulator agrees with maps of healpy
    assert 2.5 <= z["val_true"].min() < 3 and 9.5 < z["val_true"].max() <= 10
    with h5py.File(test_sets / "test2_cnn_nside8_fsky0.5.h5") as h:
        x, par = torch.from_numpy(h["maps"][:] * h["mask"][:]).float(), h["ell_ep_bp"][:]
    assert np.array_equal(z["test_true"], par)
    net = train.build(arch, 2, torch.from_numpy(sky_mask(0.5, 8)).float(), 2)
    net.load_state_dict(torch.load(f"{out}.pt", weights_only=True))
    with torch.no_grad():
        y = net.eval()(net.features(x) if arch == "regression" else x).numpy()
    assert np.allclose(6.25 + 7.5 / 12**0.5 * y, z["test_pred"], rtol=1e-4)


def test_kt19_protocol_is_for_nnhealpix_only(test_sets, tmp_path):
    with pytest.raises(SystemExit):
        run_main(train, *SMALL, "--arch", "spectral", "--protocol", "kt19", "--test_sets", test_sets, "--outdir", tmp_path)
    assert not list(tmp_path.iterdir())


def test_kt19_protocol_has_dropout_and_stops_without_progress(test_sets, tmp_path, monkeypatch):
    built, build = [], train.build
    monkeypatch.setattr(train, "build", lambda *a, **k: built.append(build(*a, **k)) or built[-1])
    monkeypatch.setattr(train, "KT19", dict(train.KT19, lr=0.0, patience=1, stop=3))
    for protocol in ("kt19", "stored"):
        run_main(train, *SMALL, "--arch", "nnhealpix", "--protocol", protocol, "--epochs", 6,
                 "--test_sets", test_sets, "--outdir", tmp_path)
    assert [next(m.p for m in n.modules() if isinstance(m, torch.nn.Dropout)) for n in built] == [0.2, 0.0]
    r = json.loads((tmp_path / "t2_nnhealpix_kt19_fsky0.05_noise0_seed42.json").read_text())
    assert len(r["history"]) == 4  # nothing changes without a learning rate: the best epoch is the first


def test_predictions_come_from_the_best_epoch(test_sets, tmp_path, monkeypatch):
    """The training is made to diverge after the first epoch; the stored network must be the first one."""
    class Diverge:
        def __init__(self, optimizer, *_, **__):
            self.optimizer, self.n = optimizer, 0

        def step(self):
            self.n += 1
            self.optimizer.param_groups[0]["lr"] = 2e-3 if self.n < 24 else 10.0

        def state_dict(self):
            return {}

    monkeypatch.setattr(torch.optim.lr_scheduler, "OneCycleLR", Diverge)
    run_main(train, "--test", 1, "--noise", 5, "--arch", "regression", "--protocol", "stored", "--n_train", 6000,
             "--n_val", 200, "--epochs", 3, "--test_sets", test_sets, "--outdir", tmp_path)
    r = json.loads((tmp_path / "t1_regression_stored_fsky1_noise5_seed42.json").read_text())
    z, val = np.load(tmp_path / "t1_regression_stored_fsky1_noise5_seed42_pred.npz"), [q[2] for q in r["history"]]
    assert val[0] < min(val[1:])
    assert (100 * np.abs(z["val_pred"] / z["val_true"] - 1)).mean() == pytest.approx(val[0], rel=1e-4)


@pytest.mark.parametrize("arch,protocol", [("nnhealpix", "kt19"), ("nnhealpix", "fresh"), ("regression", "stored")])
def test_interrupted_run_resumes_and_locked_run_is_skipped(test_sets, tmp_path, monkeypatch, capsys, arch, protocol):
    args = (*SMALL, "--arch", arch, "--protocol", protocol, "--epochs", 4, "--test_sets", test_sets, "--outdir", tmp_path)
    tag, replace, n = f"t2_{arch}_{protocol}_fsky0.05_noise0_seed42", train.os.replace, []

    def stop_in_epoch_3(src, dst):
        n.append(1)
        if len(n) == 3:
            raise KeyboardInterrupt
        replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(train.os, "replace", stop_in_epoch_3)
        with pytest.raises(KeyboardInterrupt):
            run_main(train, *args)
    assert (tmp_path / f"ckpt_{tag}.pt").exists()
    with open(tmp_path / f"lock_{tag}", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_main(train, *args)
        assert "running elsewhere" in capsys.readouterr().out
        assert not (tmp_path / f"{tag}.json").exists()
    run_main(train, *args)
    assert "resumed at epoch 3" in capsys.readouterr().out
    r = json.loads((tmp_path / f"{tag}.json").read_text())
    assert [q[0] for q in r["history"]] == [1, 2, 3, 4]
    if protocol != "kt19":  # the learning rate continues where it was
        steps = -(-96 // r["batch"])  # in one epoch
        want = torch.optim.lr_scheduler.OneCycleLR(torch.optim.Adam([torch.zeros(1)]), r["lr"], total_steps=4 * steps)
        rates = [want.get_last_lr()[0] for _ in range(3 * steps) if want.optimizer.step() or want.step() or True]
        assert [q[3] for q in r["history"]][1:] == pytest.approx(rates[steps - 1::steps])
    run_main(train, *args)
    assert "done already" in capsys.readouterr().out


def test_checkpoint_with_other_validation_maps_is_refused(test_sets, tmp_path, monkeypatch):
    """A run that continues on other validation maps would compare its epochs on different maps."""
    args = (*SMALL, "--arch", "nnhealpix", "--protocol", "fresh", "--epochs", 2, "--test_sets", test_sets, "--outdir", tmp_path)

    def stop(src, dst):
        os.rename(src, dst)
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(train.os, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            run_main(train, *args)
    with monkeypatch.context() as mp:
        mp.setattr(train, "VAL_SEED", train.VAL_SEED + 1)
        with pytest.raises(RuntimeError, match="validation error of the checkpoint"):
            run_main(train, *args)
    run_main(train, *args)
    assert (tmp_path / "t2_nnhealpix_fresh_fsky0.05_noise0_seed42.json").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_run_moves_between_cpu_and_gpu(test_sets, tmp_path, monkeypatch):
    """The checkpoint of a CPU is accepted by a GPU: both have the same validation maps."""
    args = (*SMALL, "--arch", "nnhealpix", "--protocol", "stored", "--epochs", 2, "--test_sets", test_sets, "--outdir", tmp_path)

    def stop(src, dst):
        os.rename(src, dst)
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(train.os, "replace", stop)
        mp.setattr(train.torch.cuda, "is_available", lambda: False)
        with pytest.raises(KeyboardInterrupt):
            run_main(train, *args)
    run_main(train, *args)
    assert json.loads((tmp_path / "t2_nnhealpix_stored_fsky0.05_noise0_seed42.json").read_text())["device"] == "cuda"


def test_spectrum_regression_learns(test_sets, tmp_path):
    run_main(train, "--test", 1, "--noise", 5, "--arch", "regression", "--protocol", "stored", "--n_train", 6000,
             "--n_val", 500, "--epochs", 10, "--test_sets", test_sets, "--outdir", tmp_path)
    r = json.loads((tmp_path / "t1_regression_stored_fsky1_noise5_seed42.json").read_text())
    assert r["val_error"] < 5  # the optimum is 2.4, and always answering 12.5 gives 37


def test_tau_is_predicted_in_physical_units(test_sets, tmp_path):
    run_main(train, "--test", 3, "--arch", "regression", "--protocol", "stored", "--n_train", 4000,
             "--n_val", 300, "--epochs", 8, "--test_sets", test_sets, "--outdir", tmp_path)
    z = np.load(tmp_path / "t3_regression_stored_fsky1_noise0_seed42_pred.npz")
    for k in ("val", "test"):
        p, t = z[k + "_pred"][:, 0], z[k + "_true"][:, 0]
        assert np.abs(p / t - 1).mean() < 0.15 and np.corrcoef(p, t)[0, 1] > 0.8  # always answering 0.055 gives 0.25


def test_run_list_matches_the_names_of_the_runs(test_sets, tmp_path, monkeypatch, capsys):
    lines, names = run_list.gpu() + run_list.cpu() + run_list.nside32(), run_list.names()
    assert len(lines) == len(set(lines)) == len(names) == len(set(names))
    assert {q.split()[3] for q in lines} == set(train.RECIPE)
    assert all(q.split()[3] in ("spectral", "general") for q in run_list.gpu())
    made = []
    monkeypatch.setattr(train, "run_name", lambda a, name=train.run_name: made.append(name(a)) or "x")
    (tmp_path / "x.json").touch()  # every run is done already
    for q in lines:
        run_main(train, *q.split(), "--test_sets", test_sets, "--outdir", tmp_path)
    assert made == names


def test_example_of_the_model_card(test_sets, tmp_path, monkeypatch):
    """The code in MODEL_CARD.md gives the stored predictions."""
    run_main(train, "--test", 2, "--arch", "spectral", "--protocol", "fresh", "--n_train", 64, "--n_val", 32,
             "--epochs", 1, "--test_sets", test_sets, "--outdir", tmp_path / "networks")
    card = (Path(train.__file__).parent / "MODEL_CARD.md").read_text()
    code = re.search(r"```python\n(.*?)```", card, re.S)[1]
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repository, name: str(tmp_path / name)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with h5py.File(test_sets / "test2_cnn_fsky1.0.h5") as h:
        names = {"qu": torch.from_numpy(h["maps"][:]).float()}
    exec(code, names)
    stored = np.load(tmp_path / "networks" / "t2_spectral_fresh_fsky1_noise0_seed42_pred.npz")["test_pred"]
    assert np.allclose(names["peaks"].numpy(), stored, rtol=1e-4)
