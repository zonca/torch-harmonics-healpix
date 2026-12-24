"""The code in the documentation runs, and gives what the text says."""

import re
import runpy
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pytest
import torch

import torch_harmonics_healpix as thh

ROOT = Path(__file__).resolve().parent.parent


def blocks(name):
    """Python blocks of a page."""
    return re.findall(r"```python\n(.*?)```", (ROOT / name).read_text(), re.S)


@pytest.mark.parametrize("page", ["README.md", "docs/src/content/docs/index.md"])
def test_first_example(page):
    (code,) = blocks(page)
    names: dict = {}
    exec(code, names)
    assert names["eb"].shape == (8, 2, 48, 48) and names["estimates"].shape == (8, 3)
    if "alm" in names:
        assert names["alm"].shape == (8, 48, 48) and names["back"].shape == (8, 3072)


def test_network_example(tmp_path, monkeypatch):
    estimate, save_and_load, own_network = blocks("docs/src/content/docs/network.md")
    names = {"torch": torch, "mask": torch.arange(3072) < 1000, "maps": torch.randn(5, 3, 3072)}
    exec(estimate, names)
    assert names["estimates"].shape == (5, 2)

    monkeypatch.chdir(tmp_path)
    first = names["net"]
    exec(save_and_load, names)
    assert names["net"] is not first
    assert torch.equal(names["net"](names["maps"]), first.eval()(names["maps"]))

    names = {}
    exec(own_network, names)
    assert names["x"].shape == (5, 1, 64, 128) and names["y"].shape == (5, 1, 3072)
    m = torch.from_numpy(hp.synfast(np.ones(48), 16, lmax=47)).float()[None, None]
    want = thh.InverseHealpixSHT(16, 48)(thh.HealpixSHT(16, 48)(m))
    assert torch.allclose(names["to_healpix"](names["to_grid"](m)), want, atol=1e-4)  # the grid loses nothing


def test_transform_examples_against_healpy():
    from_healpy, iterations, spectrum, random_fields = blocks("docs/src/content/docs/transforms.md")
    nside, lmax = 16, 33
    m = hp.synfast(np.ones(lmax), nside, lmax=lmax - 1)
    alm = hp.map2alm(m, lmax=lmax - 1, iter=0)
    names = {"lmax": lmax, "alm": alm}
    exec(from_healpy, names)
    assert np.array_equal(names["alm"], alm)

    names = {"HealpixSHT": thh.HealpixSHT, "InverseHealpixSHT": thh.InverseHealpixSHT, "torch": torch,
             "nside": nside, "lmax": lmax, "maps": torch.from_numpy(m).float()}
    exec(iterations, names)
    exec(spectrum, names)
    assert np.allclose(names["cl"], hp.anafast(m, lmax=lmax - 1, iter=3), rtol=1e-3)

    torch.manual_seed(0)
    cl = 1 / (1 + torch.arange(lmax))
    names |= {"n": 4000, "cl": cl}
    exec(random_fields, names)
    # the variance of a map is the sum of (2l + 1) C_l / 4 pi
    expected = float(((2 * torch.arange(lmax) + 1) * cl).sum() / (4 * np.pi))
    assert float(names["maps"].var()) == pytest.approx(expected, rel=0.02)
    assert not names["maps"].is_complex()


def test_tutorial(tmp_path):
    """The complete tutorial, in about a minute. The output on the page is the one of a real run, up to small differences."""
    tutorial = runpy.run_path(str(ROOT / "docs" / "make_tutorial.py"))
    page = tutorial["PAGE"].read_text()
    on_page = [block[3] or "" for block in tutorial["BLOCK"].finditer(page)]
    printed = tutorial["run"](page, tmp_path)
    number = r"\d+\.?\d*"
    assert [re.sub(number, "#", text) for text in printed] == [re.sub(number, "#", text) for text in on_page]
    weights, training, comparison, result = [
        ([float(x) for x in re.findall(number, new)], [float(x) for x in re.findall(number, old)])
        for new, old in zip(printed, on_page) if new]
    assert weights[0] == weights[1]
    assert np.allclose(training[0][-2:], training[1][-2:], atol=0.05)  # the errors of the last epoch
    assert np.allclose(comparison[0], comparison[1], atol=0.05)
    assert np.allclose(result[0], result[1], atol=0.3)
    assert [f.name for f in sorted(tmp_path.iterdir())] == re.findall(r"assets/(tutorial-\d\.png)", page)


@pytest.mark.parametrize("option", [(), ("--polarization",)])
def test_example_script(option, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["spectrum_peak.py", "--maps", "128", "--epochs", "1", *option])
    runpy.run_path(str(ROOT / "examples" / "spectrum_peak.py"), run_name="__main__")
    assert "epoch 1: mean error on new maps" in capsys.readouterr().out
