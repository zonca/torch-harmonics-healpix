#!/bin/bash
#SBATCH --job-name=thh-gpu
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --account=soap
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results/logs/gpu_%A_%a.out
# The SpectralCNN trainings, one on each GPU (V100 or A100).
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
nvidia-smi -L
run_list gpu 1
