---
title: Overview
description: "HEALPix maps in torch-harmonics: transforms and a convolutional network in PyTorch"
---

[HEALPix](https://healpix.sourceforge.io) maps in [torch-harmonics](https://github.com/NVIDIA/torch-harmonics):

- **Spherical harmonic transforms** of HEALPix maps in PyTorch, for scalar fields and for Stokes Q and U.
  They run in batches on CPU or GPU, are differentiable, and give the same numbers as healpy.
- **`SpectralCNN`**, a convolutional network for the sphere with its convolutions in harmonic space. It
  estimates parameters from HEALPix maps, with or without a mask. On the full sky the estimates do not depend on
  the orientation of the sky.

The coefficients have the layout and the conventions of torch-harmonics, so all of its layers can be applied
to HEALPix maps.

## Installation

```bash
pip install git+https://github.com/zonca/torch-harmonics-healpix
```

It needs Python 3.11 or later. This also installs torch-harmonics and the version of torch that it requires, on Linux with
support for NVIDIA GPUs. On a computer without a GPU, a much smaller build is enough:

```bash
pip install git+https://github.com/zonca/torch-harmonics-healpix --extra-index-url https://download.pytorch.org/whl/cpu
```

In the same way, `whl/cu126` in place of `whl/cpu` selects the build for CUDA 12.6, which older GPUs need. healpy is not needed.

## In one minute

```python
import torch
from torch_harmonics_healpix import HealpixSHT, InverseHealpixSHT, SpectralCNN

nside = 16
maps = torch.randn(8, 12 * nside**2)          # 8 maps, RING ordering

alm = HealpixSHT(nside)(maps)                 # complex, (8, lmax, mmax) = (8, 48, 48)
back = InverseHealpixSHT(nside)(alm)          # (8, 3072), band-limited

qu = torch.randn(8, 2, 12 * nside**2)         # Stokes Q and U
eb = HealpixSHT(nside, spin=2)(qu)            # E and B, (8, 2, 48, 48)

net = SpectralCNN(nside, n_out=3, spins=(2,)) # three parameters from Q and U
estimates = net(qu)                           # (8, 3)
```

Next: [the transforms](./transforms/), [the network](./network/), and [a complete training](./example/).

If you have never trained a neural network, start with [the example](./example/): it goes from the simulations to the
estimates in one page of code. Then read [what the network does](./network/#what-it-does) and
[what to check before trusting a result](./network/#checks-before-trusting-a-result).

## When to use it

| You want to | Use |
|---|---|
| put a harmonic transform of HEALPix maps in a network or in a loss, on a GPU | this library |
| estimate parameters from low-resolution maps, N<sub>side</sub> up to about 128 | this library |
| transform single maps at high resolution, N<sub>side</sub> of 512 or more | [healpy](https://healpy.readthedocs.io) or [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc) |
| work on latitude-longitude grids | [torch-harmonics](https://github.com/NVIDIA/torch-harmonics) |

## Citation

The library was written for the paper *Spectral and pixel-space convolutional networks for CMB parameter
estimation on HEALPix maps* (A. Zonca, in preparation), which measures how close the network gets to the
optimal estimate. The code of the paper is in the directory
[`paper/`](https://github.com/zonca/torch-harmonics-healpix/tree/main/paper) of the repository.
