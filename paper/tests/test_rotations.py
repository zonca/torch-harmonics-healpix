"""rotations.py: the rotated maps, and the statistics of estimators that depend on the orientation or do not."""

import json

import healpy as hp
import numpy as np
import pytest

import rotations
import train

from helpers import run_main


@pytest.fixture(scope="module")
def rotated(polarization):
    return rotations.rotate(polarization[0][:6].astype(np.float32), 3)


def test_rotated_maps_keep_the_spectra_and_nothing_else(polarization, rotated):
    maps = polarization[0][:6]
    assert np.allclose(rotated[0], maps, atol=1e-4 * np.abs(maps).max())
    spectra = np.array([[hp.anafast([0 * m[0], *m], lmax=47, iter=10)[1:3, 2:31] for m in r] for r in rotated])
    bright = spectra[0] > 1e-3 * spectra[0].max(-1, keepdims=True)
    assert np.abs(spectra[1:] / spectra[0] - 1)[:, bright].max() < 0.02
    correlation = [np.corrcoef(rotated[0, i].ravel(), rotated[1, i].ravel())[0, 1] for i in range(6)]
    assert np.abs(correlation).max() < 0.5


def test_statistics_of_the_orientation():
    rng, truth = np.random.default_rng(0), np.random.default_rng(1).uniform(5, 20, (4000, 2))
    same = truth + rng.standard_normal(truth.shape)  # an error that does not depend on the orientation
    mixed = same + 2 * rng.standard_normal((8, *truth.shape))  # and one that does
    a, b = rotations.orientation(np.repeat(same[None], 8, 0), truth), rotations.orientation(mixed, truth)
    assert a["share"] < 1e-12 and a["error"] == pytest.approx(a["averaged"])
    assert b["share"] == pytest.approx(4 / 5, abs=0.02)
    assert b["averaged"] / a["error"] == pytest.approx((1 + 4 / 8) ** 0.5, abs=0.03)


def test_trained_networks_are_read_and_applied(test_sets, tmp_path):
    """The script stops if the maps that are not rotated do not give the stored error."""
    for arch, protocol in (("regression", "stored"), ("nnhealpix", "kt19")):
        run_main(train, "--test", 2, "--arch", arch, "--protocol", protocol, "--n_train", 256,
                 "--n_val", 64, "--epochs", 3, "--test_sets", test_sets, "--outdir", tmp_path)
    args = ("--test_sets", test_sets, "--weights", tmp_path, "--results", tmp_path, "--n", 2)
    run_main(rotations, *args)
    r = json.loads((tmp_path / "rotations.json").read_text())
    assert set(r) == {"regression_stored", "nnhealpix_kt19"} and all(0 < d["share"] < 1 and d["n_seeds"] == 1 for d in r.values())
    f = tmp_path / "t2_nnhealpix_kt19_fsky1_noise0_seed42.json"
    f.write_text(json.dumps(dict(json.loads(f.read_text()), test_error=[1.0, 1.0])))
    with pytest.raises(RuntimeError, match="not rotated"):
        run_main(rotations, *args)
