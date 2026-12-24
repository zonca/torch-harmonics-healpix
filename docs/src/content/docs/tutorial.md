---
title: "Tutorial: your first network"
description: "For astronomers who have never trained a neural network: from simulated HEALPix maps to an estimate with its error"
---

This tutorial is for people who know HEALPix maps and power spectra, and have never trained a neural network. You need some
Python and numpy, and no GPU: everything runs in one or two minutes on a laptop.

You will train a network that looks at a noisy map, with the Galactic plane masked, and tells where the power spectrum
of the sky has its peak.

## The idea

A neural network is a function with many adjustable numbers, its **weights**. Here the input is a map and the output is
one number, the estimate of a parameter. At first the weights are random, and so is the output.

**Training** means showing the network many simulated maps for which you know the right answer, and changing the weights a little each time,
so that the output gets closer to it. After the training the weights stay fixed, and the network can be applied to a new map.

So you need one thing: **a simulation that makes maps like your data, for any value of the parameter**. You do not need to
write a likelihood. This is why networks are interesting when the likelihood is too hard to write or to compute. When
you can compute it, use it: on average, no network can do better.

## Install

```bash
pip install git+https://github.com/zonca/torch-harmonics-healpix \
    --extra-index-url https://download.pytorch.org/whl/cpu
pip install healpy matplotlib
```

This is the smaller installation, for a computer without a GPU. Then paste the blocks below, in order, into a notebook.

## 1. Simulate the maps

Each map is a random sky whose power spectrum has a peak at some multipole between 4 and 12, plus white noise. All the skies have the
same variance: only the size of the spots changes. We make 5000 maps, and keep the true position of the peak of each one.

```python
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_harmonics_healpix import SpectralCNN

np.random.seed(1)
torch.manual_seed(1)

nside, lmax = 8, 16
npix = hp.nside2npix(nside)
ell = np.arange(lmax + 1)

def simulate(peak):
    cl = np.exp(-((ell - peak) ** 2) / 8)
    cl /= np.sum((2 * ell + 1) * cl) / (4 * np.pi)      # variance of the sky: 1
    return hp.synfast(cl, nside, lmax=lmax) + np.random.normal(0, 0.4, npix)

peaks = np.random.uniform(4, 12, 5000)
maps = np.array([simulate(peak) for peak in peaks])
```

We observe only the pixels more than 30° away from the Galactic plane, which is half of the sky. The others are set to zero:

```python
latitude = hp.pix2ang(nside, np.arange(npix), lonlat=True)[1]
mask = np.abs(latitude) > 30
maps[:, ~mask] = 0
```

These are the maps with the lowest and the highest peak. A peak at a low multipole gives larger spots:

```python
plt.figure(figsize=(9, 3))
for panel, i in enumerate([peaks.argmin(), peaks.argmax()]):
    shown = np.where(mask, maps[i], hp.UNSEEN)
    hp.mollview(shown, sub=(1, 2, panel + 1), min=-3, max=3, cmap="RdBu_r",
                title=f"peak at multipole {peaks[i]:.1f}")
plt.show()
```

![Two simulated maps with the Galactic plane masked. The map with the peak at multipole 4 has large spots, the map with the peak at multipole 12 small ones.](../../assets/tutorial-1.png)

## 2. Prepare the data

PyTorch works with its own arrays, called tensors. The network wants maps with the shape (number of maps, number of fields, number of pixels). Here
there is one field.

```python
train, test = slice(0, 4000), slice(4000, 5000)

x = torch.tensor(maps, dtype=torch.float32)[:, None]        # (5000, 1, 768)

mean, std = peaks[train].mean(), peaks[train].std()
y = torch.tensor((peaks - mean) / std, dtype=torch.float32)[:, None]
```

Two things happen here that you will do every time:

- **Some maps are kept aside.** The network learns from the first 4000 maps only. The last 1000 tell how well it
  does on maps it has never seen, which is what matters for real data.
- **The parameter is rescaled** to zero mean and unit variance. Networks learn best when the numbers are of order one. We undo this
  at the end.

## 3. Create the network

```python
net = SpectralCNN(
    nside,
    n_out=1,                  # one parameter to estimate
    spins=(0,),               # one scalar field; (2,) would be Q and U
    mask=torch.tensor(mask),
    lmax=lmax + 1,            # number of multipoles, from 0 to 16
    channels=16, blocks=3,    # a small network, to be fast
)
print(sum(p.numel() for p in net.parameters()), "weights")
```

```text
10497 weights
```

`SpectralCNN` filters the map several times, as you would do by multiplying its a<sub>ℓm</sub> by a beam. The shape of each beam is not
chosen by you: it is learned in the training. [The network](../network/) has the details.

## 4. Train it

```python
def predict(x):
    net.eval()                # the network is being used
    with torch.no_grad():
        return net(x)[:, 0].numpy() * std + mean

epochs = 6
batches = 63                  # 4000 maps, 64 at a time
optimizer = torch.optim.Adam(net.parameters())
schedule = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=3e-3, total_steps=epochs * batches)

for epoch in range(epochs):
    net.train()               # the network is being trained
    for batch in torch.randperm(4000).split(64):
        loss = torch.nn.functional.mse_loss(net(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    error_train = np.abs(predict(x[:1000]) - peaks[:1000]).mean()
    error_test = np.abs(predict(x[test]) - peaks[test]).mean()
    print(f"epoch {epoch + 1}: error {error_train:.2f} on training maps, "
          f"{error_test:.2f} on new maps")
```

```text
epoch 1: error 1.31 on training maps, 1.30 on new maps
epoch 2: error 0.33 on training maps, 0.33 on new maps
epoch 3: error 0.24 on training maps, 0.26 on new maps
epoch 4: error 0.24 on training maps, 0.25 on new maps
epoch 5: error 0.23 on training maps, 0.25 on new maps
epoch 6: error 0.23 on training maps, 0.25 on new maps
```

The words you will find everywhere:

| Word | Meaning |
|---|---|
| **loss** | the number that the training makes small: here the mean of (estimate − truth)² |
| **batch** | the few maps used for one change of the weights |
| **epoch** | one pass over all the training maps |
| **`backward()`** | computes how the loss changes with each weight |
| **optimizer** | changes each weight in the direction that decreases the loss; Adam is the usual choice |
| **learning rate** | how large these changes are. It is the setting that matters most: too large and the error jumps up and down, too small and the training takes forever. `OneCycleLR` increases it at the start and decreases it at the end |

**Compare the two columns.** Here they agree. If the error on training maps were much smaller than on new maps, the network would be
memorizing its maps instead of learning, which is called **overfitting**. The cure is more simulations.

## 5. Look at the estimates

```python
truth, estimate = peaks[test], predict(x[test])

plt.figure(figsize=(4.5, 4.5))
plt.plot(truth, estimate, ".", markersize=4)
plt.plot([4, 12], [4, 12], color="black")
plt.xlabel("true multipole of the peak")
plt.ylabel("estimate of the network")
plt.gca().set_aspect("equal")
plt.show()
```

![Estimates of the network against the true values, for 1000 new maps. The points follow the diagonal.](../../assets/tutorial-2.png)

Always make this plot. The points should follow the diagonal over the whole range. A network that has learned nothing gives a horizontal line:
it always answers the mean of the training values.

The network knows only the range of its training. If the peak is at multipole 14, it answers about 13.3, which is wrong by more than
twice its usual error. For this reason, simulate a range wider than the one you care about.

## 6. Is it any good?

An error means little without something to compare it with. Here are two other estimates: always answering 8, the middle of the range, and
a fit to the power spectrum of the masked maps. The fit is a second-degree polynomial in the logarithms of the C<sub>ℓ</sub>, from the same 4000 maps.

```python
logs = np.log([hp.anafast(m, lmax=lmax)[2:] for m in maps])
first, second = np.triu_indices(logs.shape[1])
columns = np.column_stack([np.ones(5000), logs, logs[:, first] * logs[:, second]])
coefficients = np.linalg.lstsq(columns[train], peaks[train], rcond=None)[0]
fit = columns[test] @ coefficients

print(f"always 8:            {np.abs(8 - truth).mean():.2f}")
print(f"fit to the spectrum: {np.abs(fit - truth).mean():.2f}")
print(f"network:             {np.abs(estimate - truth).mean():.2f}")
```

```text
always 8:            1.98
fit to the spectrum: 0.27
network:             0.25
```

The network does as well as a good fit to the spectrum. For this problem it could not do much better: the sky is Gaussian, and its power
spectrum contains almost all the information. This is why it makes a good first test, since you know what to expect. But nobody told
the network what a power spectrum is: it learned what to measure from the maps alone. It becomes useful when you do not know
which quantity to measure, or when the mask and the noise make it hard to use.

## 7. Use it on a map

The network is ready for one more map, such as your data. Its error is the scatter of the estimates around the truth, for simulated maps
with a similar estimate:

```python
data = simulate(7.3)          # pretend that this is the observed map
data[~mask] = 0

result = predict(torch.tensor(data, dtype=torch.float32)[None, None])[0]
similar = np.abs(estimate - result) < 1
error = np.std(estimate[similar] - truth[similar])
print(f"peak at multipole {result:.1f} ± {error:.1f}")
```

```text
peak at multipole 7.3 ± 0.3
```

The network always gives an answer, even for a map that looks nothing like its training maps, and it does not warn you. **The result is only as good as the simulations**: they
need the same mask, noise, beam, and foregrounds as the data.

## Your own problem

1. Replace `simulate` with your simulation, and `peaks` with your parameters.
2. Set `nside`, `n_out` (how many parameters), and `spins`: `(2,)` for Q and U, `(0, 2)` for T, Q, and U.
3. Remove `lmax`, `channels`, and `blocks`. The default network is larger, and for N<sub>side</sub> = 16 or more a GPU is
   worth it. To use one, add `.to("cuda")` to the network, to `x`, and to `y`, and `.cpu()` before `.numpy()`.
4. Use as many simulations as you can.
5. Go through the [checks before trusting a result](../network/#checks-before-trusting-a-result).

[`examples/spectrum_peak.py`](https://github.com/zonca/torch-harmonics-healpix/blob/main/examples/spectrum_peak.py) solves almost the same problem in one
script. It makes the maps with the library itself, without healpy, and also works with Q and U.
