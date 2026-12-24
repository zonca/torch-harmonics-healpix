#!/bin/bash
#SBATCH --job-name=thh-cpu
#SBATCH --partition=gen
#SBATCH --account=soap
#SBATCH --constraint=graniterapids
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=1-12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results/logs/cpu_%j.out
# The trainings of the regression and of NNhealpix, on one node with 256 cores.
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
export OMP_NUM_THREADS=16
run_list cpu 16
