#!/bin/bash
#SBATCH --job-name=thh-nmt-stab
#SBATCH --partition=gen
#SBATCH --account=soap
#SBATCH --output=/mnt/home/azonca/torch-harmonics-healpix/results_v4b/mcmc_namaster_stab_%j.out
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

# Stability check: NaMaster Test 2 at f_sky=0.5 on 5000 maps (superset of
# the 1000-map test set — same seed, so the first 1000 maps are identical).
# Not a paper number; validates that the 1000-map mean is not tail-noise.

set -e
export PYTHONUNBUFFERED=1
export PATH=/mnt/home/azonca/micromamba/envs/namaster/bin:$PATH
export PYTHONPATH=/mnt/home/azonca/torch-harmonics-healpix/src

cd /mnt/home/azonca/torch-harmonics-healpix
mkdir -p results_v4b

python3 scripts/run_mcmc_namaster_v4.py \
    --n_maps 5000 \
    --fsky 0.5 \
    --output results_v4b/mcmc_namaster_test2_v4b_stability_fsky0.5.json

echo "=== DONE ==="
