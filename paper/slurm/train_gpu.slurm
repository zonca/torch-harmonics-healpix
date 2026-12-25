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
# The SpectralCNN trainings, one on each GPU (V100 or A100). The arguments select a part of a list, for example Test 3 with noise:
#   sbatch --array=0-2 train_gpu.slurm "test 3.*f_sky 0.5"
#   sbatch --array=0-2 train_gpu.slurm "test 3.*f_sky 0.5" cpu
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
nvidia-smi -L
run_list ${2:-gpu} 1 "$1"
