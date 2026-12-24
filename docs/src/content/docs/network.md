---
title: The network
description: "What SpectralCNN does, how to train it, and what to check before trusting a result"
---

`SpectralCNN` estimates a few parameters from one or more HEALPix maps.

```python
from torch_harmonics_healpix import SpectralCNN

net = SpectralCNN(
    nside=16,
    n_out=2,          # number of parameters
    spins=(0, 2),     # T, Q, U
    mask=mask,        # observed pixels, or None
)
estimates = net(maps)  # (batch, 3, npix) to (batch, 2)
```

## What it does

1. **Input.** The maps are transformed to harmonic coefficients, up to degree 3 N<sub>side</sub> − 1, and evaluated on
   a latitude-longitude grid. Q and U become maps of E and B, which are scalars. All the observed pixels
   contribute; nothing is interpolated.
2. **Convolutions.** Each block is a [`SpectralConv`](../api/), batch normalization, and ReLU. A convolution on the
   sphere multiplies each harmonic coefficient by a number that depends only on the degree ℓ. These numbers
   are the weights of the network, one for each degree and each pair of input and output channels.
3. **Output.** The mean of each channel over the sphere, weighted by area, goes into two fully connected layers.

## Symmetry

The filters are isotropic, so the network has the symmetry of the problem: if the sky is rotated, the output
does not change. This holds to a few per cent of the scatter of the output, limited by the pixels and by the ReLU. Because
of it, the network needs few weights (0.15 million for N<sub>side</sub> = 16) and few training maps.

A mask breaks the symmetry, since the mask does not rotate with the sky. The network still uses isotropic filters, and
receives the mask as one more input channel.

With `isotropic=False` there is one complex weight for each (ℓ, m), and the network can treat the poles and
the equator differently. This is useful if the data depend on the coordinates, for example with a scanning pattern.
For N<sub>side</sub> = 16 there are about 50 times more weights.

## The input maps

`spins` lists the fields, in the order of the channels. Zero is a scalar map, and 2 a pair of Q and U.

| Data | `spins` | Shape of the input |
|---|---|---|
| temperature | `(0,)` | `(batch, 1, npix)` |
| polarization | `(2,)` | `(batch, 2, npix)` |
| T, Q, U | `(0, 2)` | `(batch, 3, npix)` |
| polarization at three frequencies | `(2, 2, 2)` | `(batch, 6, npix)` |

There is no normalization of the input: the first batch normalization takes care of it. If the fields have very
different units, scale them to similar values.

## Training

These settings work well for the problems of the paper. [The tutorial](../tutorial/) shows a complete training, step by step.

- **Standardize the targets** to zero mean and unit variance.
- **Learning rate:** Adam with `torch.optim.lr_scheduler.OneCycleLR`, maximum 2e-3, batches of 256 maps. Smaller
  batches make the batch normalization noisier, which limits the accuracy.
- **New maps at each epoch.** If the maps are simulations, draw them again at every epoch with
  [`InverseHealpixSHT`](../transforms/), instead of storing them: on a GPU it takes a small fraction of the time.
- **No dropout and no weight decay.** With new maps at each epoch there is nothing to overfit.
- **Keep the weights of the epoch with the smallest validation error.** The error can change by a few per cent from one
  epoch to the next, even at the end of the training, because the averages of the batch normalization fluctuate.
- **One network for each mask.** The network learns the effects of the mask it is trained with.

With the mean squared error as the loss, the output is an estimate of the *posterior mean* of the parameters, with the
distribution of the training parameters as the prior.

## Checks before trusting a result

- **Response.** Simulate maps at several known values of the parameters, and check that the estimates follow them with unit
  slope. The mean error alone is not enough: a network that always returns the center of the prior can have a moderate one.
  Near the limits of the prior the estimates move toward the center, as a posterior mean does.
- **Data.** Compare the training error with the validation error. If they separate, the network is memorizing its maps, and more
  simulations help more than a larger network.
- **Convergence.** Train twice as long. If the validation error decreases, the first training was too short.
- **Reference.** Compare with an estimator whose errors you know. If there is none for your maps, make the problem smaller, with fewer pixels
  or a simpler mask, until the likelihood can be computed.
- **Validity.** The network knows only maps like those of its training. If the resolution, the noise, the mask, or the
  range of the parameters changes, simulate again and train again.

## Saving and loading

The mask and the tables of the transforms are not saved with the weights. Create the network with the same arguments,
then load the weights:

```python
torch.save(net.state_dict(), "network.pt")

net = SpectralCNN(nside=16, n_out=2, spins=(0, 2), mask=mask)
net.load_state_dict(torch.load("network.pt", weights_only=True))
net.eval()  # use the averages of the batch normalization
```

Save also the mean and the standard deviation used to standardize the targets.

## Your own network

[`SpectralConv`](../api/) is a layer like any other in PyTorch. It works on a latitude-longitude grid, whose size
depends only on `lmax`. This network returns a HEALPix map:

```python
import torch
from torch_harmonics import InverseRealSHT, RealSHT
from torch_harmonics_healpix import HealpixSHT, InverseHealpixSHT, SpectralConv, grid_shape

nside, lmax = 16, 48
grid = dict(lmax=lmax, mmax=lmax, grid="legendre-gauss")
to_grid = torch.nn.Sequential(HealpixSHT(nside, lmax), InverseRealSHT(*grid_shape(lmax), **grid))
to_healpix = torch.nn.Sequential(RealSHT(*grid_shape(lmax), **grid), InverseHealpixSHT(nside, lmax))
layers = torch.nn.Sequential(
    SpectralConv(1, 8, lmax), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
    SpectralConv(8, 1, lmax))

x = to_grid(torch.randn(5, 1, 12 * nside**2))  # (5, 1, 64, 128)
y = to_healpix(layers(x))                      # (5, 1, 3072)
```

## Limits

- The network sees degrees up to `lmax - 1`. Lower `lmax` if your maps have no information at small scales: the
  training is faster. The transform of the maps is approximate above degree 2 N<sub>side</sub>, but these degrees can
  still help.
- The memory of a training grows as `lmax`². A batch of 256 maps at the default size, for N<sub>side</sub> = 16,
  needs 7 GB. The tables of the transforms grow as `lmax`³: 5 MB at N<sub>side</sub> = 16, and 0.3 GB at 64.
