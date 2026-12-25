#!/bin/bash
#SBATCH --job-name=thh-exact
#SBATCH --partition=gen
#SBATCH --account=soap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results/logs/exact_%j.out
# The exact posteriors: the values of the paper (the largest K, reg 1e-4) and the convergence tests.
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
export OMP_NUM_THREADS=48
E="python3 paper/exact_posterior.py --test_sets $TS --outdir $OUT/exact"
$E --test 3
for K in 8 16 24; do $E --test 3 --f_sky 0.5 --noise 0.2 --K $K; done
for n in 0 5 10 15; do for K in 24 32; do $E --test 1 --noise $n --K $K; done; done
for f in 0.05 0.1 0.2 0.5 1.0; do for K in 16 24 32; do $E --test 2 --f_sky $f --K $K; done; done
for f in 0.05 0.1 0.2 0.5; do $E --test 2 --f_sky $f --K 24 --reg 1e-3; done
for f in 1.0 0.1; do for n in 1 5; do $E --test 2 --f_sky $f --noise $n --K 24; done; done
for K in 48 64; do $E --test 2 --nside 32 --f_sky 0.1 --K $K; done
$E --test 2 --nside 32 --f_sky 0.1 --K 48 --reg 1e-3
