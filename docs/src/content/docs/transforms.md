---
title: Transforms
description: "Spherical harmonic transforms of HEALPix maps: conventions, masks, precision, and speed"
---

`HealpixSHT` turns maps into harmonic coefficients, and `InverseHealpixSHT` turns coefficients into maps. Both are
`torch.nn.Module` objects without trainable weights: create them once, move them to a device with `.to(device)`,
and call them on batches of any shape.

## Conventions

- **Pixels** are in RING ordering, the default of healpy.
- **Coefficients** have the shape `(..., lmax, mmax)`: rows are the degree ℓ, columns the order m ≥ 0.
  As in torch-harmonics, `lmax` is the *number* of degrees, so the highest one is `lmax - 1`. healpy instead calls
  `lmax` the highest degree.
- **Real maps** have a<sub>ℓ,−m</sub> = (−1)<sup>m</sup> a*<sub>ℓm</sub>, so negative orders are not stored.
- **Normalization and phase** are those of healpy and of torch-harmonics (orthonormal harmonics with the
  Condon-Shortley phase).
- **Polarization** follows the HEALPix convention for the sign of U (COSMO), and E and B those of healpy. Maps
  in the IAU convention need U multiplied by −1.

To go from the arrays of healpy to these, and back:

```python
import healpy as hp
import torch

ell, m = hp.Alm.getlm(lmax - 1)
grid = torch.zeros(lmax, lmax, dtype=torch.complex128)
grid[ell, m] = torch.from_numpy(alm)      # from healpy
alm = grid[ell, m].numpy()                # to healpy
```

## From maps to coefficients

> a<sub>ℓm</sub> = (4π / N<sub>pix</sub>) Σ<sub>p</sub> m<sub>p</sub> Y*<sub>ℓm</sub>(p)

All the pixels have the same weight, as in `healpy.map2alm(..., iter=0)`. For a map with only degrees up to
2 N<sub>side</sub>, the result is accurate to about a percent; higher degrees are less accurate, because the pixels of
HEALPix are not an exact quadrature. If you need better, iterate:

```python
analysis, synthesis = HealpixSHT(nside, lmax), InverseHealpixSHT(nside, lmax)
alm = analysis(maps)
for _ in range(3):
    alm = alm + analysis(maps - synthesis(alm))
```

**Masks.** Set the unobserved pixels to zero. The result is then the pseudo-a<sub>ℓm</sub> of the observed sky.

**Power spectra.** The orders m > 0 count twice:

```python
power = alm.abs() ** 2
cl = (power[..., 0] + 2 * power[..., 1:].sum(-1)) / (2 * torch.arange(lmax) + 1)
```

## From coefficients to maps

The synthesis is exact at any resolution. For Gaussian random fields with a spectrum `cl`:

```python
alm = torch.randn(n, lmax, lmax, dtype=torch.complex64).tril()  # variance 1
alm[..., 0] = alm[..., 0].real * 2**0.5                         # real for m = 0
maps = InverseHealpixSHT(nside, lmax)(alm * cl.sqrt()[:, None])
```

With `spin=2` the coefficients are `(n, 2, lmax, lmax)`, E and B, and the maps `(n, 2, npix)`, Q and U.

## Precision, memory, and speed

The default precision is `torch.float32`, with errors of about 10<sup>−6</sup> of the largest coefficient. Use
`dtype=torch.float64` when small coefficients next to large ones matter.

Each transform is a Fourier sum along the rings of constant latitude and then a sum of Legendre functions. The tables
are computed when the object is created, and take 0.5 kB × N<sub>side</sub><sup>3</sup> in single precision
for the default `lmax`:

| N<sub>side</sub> | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| tables | 2 MB | 17 MB | 140 MB | 1.1 GB |

They are smaller with a smaller `lmax` or `mmax`. They are not saved in the state of a network. Creating a transform takes
a second or two at N<sub>side</sub> = 64, and about ten seconds at 128.

The transforms are fast on batches of maps. This is the time for 1000 maps on one NVIDIA A100, from maps to coefficients, in single
precision and with the default `lmax`:

| N<sub>side</sub> | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| scalar maps | 1.3 ms | 7 ms | 52 ms | 0.4 s |
| pairs of Q and U | 3 ms | 13 ms | 170 ms | 0.9 s |

From coefficients to maps it takes 1 to 4 times as long. On a CPU the library is faster than healpy only at low resolution: with
eight threads, from maps to coefficients, 3 times faster at N<sub>side</sub> = 16, but 1.6 times slower at 32, 3 times at 64, and 7 times
at 128.
