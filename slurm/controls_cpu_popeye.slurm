#!/bin/bash
#SBATCH --job-name=thh-v5-cpu
#SBATCH --partition=gen
#SBATCH --account=soap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=1-00:00:00
#SBATCH --array=0-7
#SBATCH --open-mode=append
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results_v5/logs/cpu_%A_%a.out
# NNhealpix (KT19) re-implementation and the pseudo-C_l MLP.
source ~/thh-aa/slurm/controls_common.sh
export OMP_NUM_THREADS=5
run_list mlp 9
run_list cpu 9
