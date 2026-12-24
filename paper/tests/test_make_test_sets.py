"""make_test_sets.py: names, layout, and attributes of the archived files, against their description."""
import pathlib

import numpy as np

import make_test_sets


def test_files_match_their_description():
    """Every file has the documented shapes and attributes, and TEST_SETS.md describes each of its datasets."""
    readme = (pathlib.Path(make_test_sets.__file__).parent / "TEST_SETS.md").read_text()
    spectra = np.tile(1.0 / (1 + np.arange(48.0)) ** 2, (5000, 1))
    grid = np.linspace(0.03, 0.08, 5000, dtype=np.float32), spectra, spectra / 10
    names = []
    for name, data in make_test_sets.make_sets(grid, 2):
        a = make_test_sets.attributes(name)
        names.append(name)
        assert name[:9] == f"test{a['test']}_cnn" and (a["nside"], a["n_maps"]) == (16, 1000)
        assert data["maps"].shape == ((2, 3072) if a["test"] == 1 else (2, 2, 3072))
        assert all(f"`{k}`" in readme for k in data)
        if "mask" in data:
            assert abs(data["mask"].mean() - a["f_sky"]) < 0.01
        if a["test"] == 1:  # signal rms below 7, so the noise is what is left
            assert a["noise_std"] == float(name[len("test1_cnn_noise"):-3]) and data["maps"].std() > 0.9 * a["noise_std"]
    assert len(names) == 10 and "`test1_cnn_noise{0,5,10,15}.h5`" in readme
    assert "`test2_cnn_fsky{1.0,0.5,0.2,0.1,0.05}.h5`" in readme and "`test3_cnn.h5`" in readme
