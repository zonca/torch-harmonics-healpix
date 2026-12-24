#!/bin/bash
#SBATCH --job-name=thh-cpu
#SBATCH --partition=preempt
#SBATCH --qos=preempt
#SBATCH --account=soap
#SBATCH --constraint=graniterapids|icelake
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=1-12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-2
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results/logs/cpu_%A_%a.out
# The trainings of the regression and of NNhealpix, 8 cores each, on whole nodes. A preempted job starts again by itself.
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
N=$(($(nproc) / 8))         # before the next line: nproc reads OMP_NUM_THREADS
export OMP_NUM_THREADS=8
run_list cpu $N
