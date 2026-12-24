# Notes for coding agents

`src/` is a small library for users, and `paper/` is the code of one paper that uses it. Keep them apart: nothing in `src/`
may import from `paper/`, or need healpy, and what only the paper needs goes to `paper/`.

## Time tracking

Timeportal project **PSM**, with **#thh** in the description (keep the hash).

## Before a commit

```bash
mypy
pytest tests
pytest paper/tests            # minutes; one file at a time while working on it
npm ci --prefix docs && npm run build --prefix docs   # DOCS_SEARCH=off on a processor without AVX
```

- After a change to `paper/train.py`, `paper/benchmark/`, or `src/`: `python paper/validate.py --test_sets $TS`.
- After a change to the code in `docs/src/content/docs/tutorial.md`: `python docs/make_tutorial.py` runs it and writes its output and figures.
- Documentation describes the present state only. History belongs to git.
- No `.h5` or `.pt` files in git: test maps are on Zenodo, weights on Hugging Face.

## Clusters

- **Popeye** (SDSC and Flatiron Institute, `ssh popeye`): all the jobs of the paper, from `paper/slurm/`. Get the code there with
  `git pull`, never with `scp` or `rsync`.
- GPUs (V100 and A100) are in the partitions `gpu` and `gpupreempt`. The V100s need a CUDA 12.6 build of torch.
- `/mnt/home` is nearly full: data go to `/mnt/sdceph/users`.
- **Expanse** (SDSC): GPU jobs only. Never submit a CPU job there.
- In `#SBATCH` lines use absolute paths: `$HOME` and `~` are not expanded.

## Things to know

- In torch-harmonics, `lmax` and `mmax` are sizes and not the largest index. In healpy they are the largest index.
- `healpy.synfast` with `new=True` takes six spectra in the order TT, EE, BB, TE, EB, TB. Without `new=True` the order differs.
- `healpy.synfast` uses the global generator of numpy and has no seed argument: see `benchmark.maps._synfast`.
- CAMB returns l (l + 1) C_l / 2 pi unless `raw_cl=True`.
- `torch.cos` in double precision crashes some builds of torch on CPUs without AVX: `sht.py` uses numpy for the geometry.
