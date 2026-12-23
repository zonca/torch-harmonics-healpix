#!/bin/bash
#SBATCH --job-name=thh-exact
#SBATCH --partition=gen
#SBATCH --account=soap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results_v5/logs/exact_%j.out
source ~/thh-aa/slurm/controls_common.sh
export OMP_NUM_THREADS=48
E="python3 scripts/exact_posterior.py --test_sets $TS --outdir $OUT/exact"
$E --test 3
for n in 0 5 10 15; do $E --test 1 --noise $n --K 24; $E --test 1 --noise $n --K 32; done
for f in 0.05 0.1 0.2 0.5 1.0; do for K in 16 24 32; do $E --test 2 --f_sky $f --K $K; done; done
for f in 0.05 0.1 0.2 0.5; do $E --test 2 --f_sky $f --K 24 --reg 1e-3; done
for f in 1.0 0.1; do $E --test 2 --f_sky $f --noise 5 --K 24; done
