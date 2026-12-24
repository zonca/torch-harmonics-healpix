# A complete training

This script learns the position of a peak in the power spectrum of random maps, on half of the sky, in about a minute
on a laptop. Everything is simulated with the library itself.

```bash
python examples/spectrum_peak.py                 # one scalar map
python examples/spectrum_peak.py --polarization  # Q and U
```

```python
--8<-- "examples/spectrum_peak.py:12:"
```
