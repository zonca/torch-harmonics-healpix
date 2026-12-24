# torch-harmonics-healpix

[![tests](https://github.com/zonca/torch-harmonics-healpix/actions/workflows/tests.yml/badge.svg)](https://github.com/zonca/torch-harmonics-healpix/actions/workflows/tests.yml)
[![documentation](https://readthedocs.org/projects/torch-harmonics-healpix/badge/?version=latest)](https://torch-harmonics-healpix.readthedocs.io/en/latest/)

[HEALPix](https://healpix.sourceforge.io) maps in [torch-harmonics](https://github.com/NVIDIA/torch-harmonics):

- **Spherical harmonic transforms** of HEALPix maps in PyTorch, for scalar fields and for Stokes Q and U.
  They run in batches on CPU or GPU, are differentiable, and give the same numbers as healpy.
- **`SpectralCNN`**, a convolutional network for the sphere with its convolutions in harmonic space. It
  estimates parameters from HEALPix maps, with or without a mask. On the full sky the estimates do not depend on
  the orientation of the sky.

```bash
pip install git+https://github.com/zonca/torch-harmonics-healpix
```

[For a computer without a GPU](https://torch-harmonics-healpix.readthedocs.io/en/latest/#installation) there is a smaller installation.

```python
import torch
from torch_harmonics_healpix import HealpixSHT, InverseHealpixSHT, SpectralCNN

nside = 16
qu = torch.randn(8, 2, 12 * nside**2)          # 8 pairs of Stokes Q and U maps, RING ordering

eb = HealpixSHT(nside, spin=2)(qu)             # E and B coefficients, (8, 2, lmax, mmax)
back = InverseHealpixSHT(nside, spin=2)(eb)    # band-limited Q and U

net = SpectralCNN(nside, n_out=3, spins=(2,))  # three parameters from Q and U
estimates = net(qu)                            # (8, 3)
```

[`examples/spectrum_peak.py`](examples/spectrum_peak.py) is a complete training that takes a minute on a laptop.

## Documentation

<https://torch-harmonics-healpix.readthedocs.io>

- [**Tutorial**](https://torch-harmonics-healpix.readthedocs.io/en/latest/tutorial/): start here if you have never trained a neural network
- [Overview](https://torch-harmonics-healpix.readthedocs.io/en/latest/), with a list of cases where another library is a better choice
- [The network](https://torch-harmonics-healpix.readthedocs.io/en/latest/network/): what it does, input maps, how to train it, what to check
- [Transforms](https://torch-harmonics-healpix.readthedocs.io/en/latest/transforms/): conventions, masks, power spectra, accuracy, memory
- [Reference](https://torch-harmonics-healpix.readthedocs.io/en/latest/api/)

The site is made with [Starlight](https://starlight.astro.build), from the pages in `docs/src/content/docs/` and the docstrings. To see it while you
edit: `cd docs && npm install && npm run dev`.

## Content of the repository

| Directory | Content |
|---|---|
| `src/` | the library, two modules |
| `tests/` | its tests, against healpy, scipy, and torch-harmonics |
| `docs/`, `examples/` | its documentation |
| [`paper/`](paper/README.md) | code and results of the paper *Spectral and pixel-space convolutional networks for CMB parameter estimation on HEALPix maps* (in preparation). It uses the library, and the library does not depend on it |

## Development

```bash
pip install -e ".[test]"
mypy
pytest tests          # under a minute
```

GitHub Actions runs these, builds the documentation, and runs the tests of the paper.

## License

[MIT](LICENSE)
