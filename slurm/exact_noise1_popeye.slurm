#!/bin/bash
#SBATCH --job-name=thh-exact-n1
#SBATCH --partition=gen
#SBATCH --account=soap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results_v5/logs/exact_%j.out
# Exact posterior at sigma_n = 1, the finite-dynamic-range control of scripts/config_list.py.
source ~/thh-aa/slurm/controls_common.sh
export OMP_NUM_THREADS=48
for f in 0.1 1.0; do python3 scripts/exact_posterior.py --test_sets $TS --outdir $OUT/exact --test 2 --f_sky $f --noise 1 --K 24; done
