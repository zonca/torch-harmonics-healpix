---
license: mit
library_name: pytorch
tags:
  - astronomy
  - cosmology
  - cmb
  - healpix
  - spherical-cnn
---

# Networks of the paper on spectral and pixel-space CNNs for HEALPix maps

Trained networks that estimate cosmological parameters from simulated maps of the cosmic microwave background at
N_side = 16, for the three tests of [Krachmalnicoff & Tomasi (2019)](https://arxiv.org/abs/1902.04083), and in one case at N_side = 32. They reproduce the
results of the paper, and are not meant for real data. For your own maps, train a network with
[the library](https://github.com/zonca/torch-harmonics-healpix): it takes about an hour on one GPU.

## Files

`networks/t{test}_{network}_{protocol}_fsky{f_sky}_noise{rms}_seed{seed}.pt` contains the weights, and the JSON file with the
same name the settings, the history of the training, and the errors on the test maps.

| Part of the name | Values |
|---|---|
| test | 1: peak of the spectrum from T; 2: peaks of the E and B spectra from Q and U; 3: τ from Q and U |
| network | `spectral`: SpectralCNN of the library; `general`: the same with `isotropic=False`; `nnhealpix`: pixel-space network; `regression`: small network on the pseudo-spectra |
| protocol | `fresh`: new training maps at every epoch; `long`: the same with twice the epochs; `stored`: the same 10^5 maps; `kt19`: protocol of Krachmalnicoff & Tomasi |
| f_sky | observed fraction of the sky |
| rms | white noise for each pixel, in μK in Test 3; the rms of the signal in Tests 1 and 2 is between 3 and 6 |
| seed | 42, 123, 777 |

The networks with `_nside32` before the seed are for Test 2 on 10% of the sky at N_side = 32. All the others are for N_side = 16.

## Use

```bash
pip install git+https://github.com/zonca/torch-harmonics-healpix huggingface_hub
```

```python
import torch
from huggingface_hub import hf_hub_download
from torch_harmonics_healpix import SpectralCNN

file = hf_hub_download("zonca/torch-harmonics-healpix", "networks/t2_spectral_fresh_fsky1_noise0_seed42.pt")
net = SpectralCNN(nside=16, n_out=2, spins=(2,))
net.load_state_dict(torch.load(file, weights_only=True))
net.eval()
with torch.no_grad():
    peaks = 12.5 + 15 / 12**0.5 * net(qu)  # qu: (n, 2, 3072), RING ordering; peaks: (n, 2), E and B
```

The networks return parameters with zero mean and unit variance. In Tests 1 and 2 the peak is `12.5 + 15 / 12**0.5 * output`, as above,
and in Test 3 `tau = 0.055 + 0.05 / 12**0.5 * output`. The networks `kt19` of Tests 1 and 2 return the peak itself.
At N_side = 32 use `nside=32` and `25 + 30 / 12**0.5 * output`.

For Test 1 use `spins=(0,)` and `n_out=1`, and for Test 3 `spins=(2,)` and `n_out=1`, with maps in μK. On a cut sky multiply the maps by
the mask and add `mask=mask`. The masks are in the [test sets](https://doi.org/10.5281/zenodo.25252749) of Test 2; Test 3 with f_sky = 0.5
uses the same one.

The other two networks are in
[`paper/benchmark/networks.py`](https://github.com/zonca/torch-harmonics-healpix/blob/main/paper/benchmark/networks.py), and `build` in
`paper/train.py` creates any of them. The input of `regression` is not the maps but `net.features(qu)`, with masked maps.

## Limits

A network is valid only for maps like those of its training: Gaussian, isotropic, with the same resolution, mask, noise, and
range of parameters. The spectra are those of `healpy.synfast` without pixel window. The outputs are point estimates of
the posterior mean, without uncertainties.

## Training data

Simulated Gaussian maps, 10^5 for each epoch, with uniform priors: 5 to 20 for the peaks (10 to 40 at
N_side = 32), 0.03 to 0.08 for τ.
The [README of the paper code](https://github.com/zonca/torch-harmonics-healpix/blob/main/paper/README.md) has the details.
