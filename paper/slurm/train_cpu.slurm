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
#SBATCH --array=0-4
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results/logs/cpu_%A_%a.out
# The trainings of the regression and of NNhealpix, with 8 threads each, on whole nodes. A preempted job starts again by itself.
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
N=$(($(nproc) / 16))        # half of the cores, limited by the memory bandwidth. Before the next line: nproc reads OMP_NUM_THREADS
export OMP_NUM_THREADS=8
run_list cpu $N
