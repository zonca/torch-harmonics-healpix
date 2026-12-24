"""make_test_sets.py: names, layout, and attributes of the archived files, against their description."""
import pathlib

import numpy as np

import make_test_sets

from helpers import run_main


def test_files_match_their_description():
    """Every file has the documented shapes and attributes, and TEST_SETS.md describes each of its datasets."""
    readme = (pathlib.Path(make_test_sets.__file__).parent / "TEST_SETS.md").read_text()
    spectra = np.tile(1.0 / (1 + np.arange(48.0)) ** 2, (5000, 1))
    grid = np.linspace(0.03, 0.08, 5000, dtype=np.float32), spectra, spectra / 10
    names = []
    for name, data in make_test_sets.make_sets(grid, 2):
        a = make_test_sets.attributes(name)
        names.append(name)
        assert name[:9] == f"test{a['test']}_cnn" and a["n_maps"] == 1000
        nside = 32 if "nside32" in name else 16
        npix = 12 * nside**2
        assert (a["nside"], a["lmax"]) == (nside, 3 * nside - 1) and a.get("sigma_p", 5.0) == 5 * nside / 16
        assert data["maps"].shape == ((2, npix) if a["test"] == 1 else (2, 2, npix))
        assert all(f"`{k}`" in readme for k in data)
        if "mask" in data:
            assert abs(data["mask"].mean() - a["f_sky"]) < 0.01
        if a["test"] == 1:  # signal rms below 7, so the noise is what is left
            assert a["noise_std"] == float(name[len("test1_cnn_noise"):-3]) and data["maps"].std() > 0.9 * a["noise_std"]
    assert len(names) == 11 and "`test2_cnn_nside32_fsky0.1.h5`" in readme and "`test1_cnn_noise{0,5,10,15}.h5`" in readme
    assert "`test2_cnn_fsky{1.0,0.5,0.2,0.1,0.05}.h5`" in readme and "`test3_cnn.h5`" in readme


def test_only_missing_files_are_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make_test_sets, "tau_grid", lambda path: None)
    monkeypatch.setattr(make_test_sets, "make_sets", lambda grid, n: iter([(f"test1_cnn_noise{k}.h5", dict(ell_p=np.ones(3))) for k in (0, 5)]))
    (tmp_path / "test1_cnn_noise0.h5").write_text("keep")
    run_main(make_test_sets, tmp_path)
    assert (tmp_path / "test1_cnn_noise0.h5").read_text() == "keep" and (tmp_path / "test1_cnn_noise5.h5").stat().st_size > 100
    assert capsys.readouterr().out == "test1_cnn_noise0.h5 exists\ntest1_cnn_noise5.h5 written\n"
