#!/bin/bash
#SBATCH --job-name=thh-n32
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --account=soap
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results/logs/n32_%A_%a.out
# The trainings at N_side = 32. The SpectralCNN needs a GPU with 32 GB:
#   sbatch --array=0-2 --gpus=v100s-pcie-32gb:1 train_nside32.slurm spectral
#   sbatch --array=0-2 train_nside32.slurm "nnhealpix|regression"
# and those with twice the epochs:
#   sbatch --gpus=v100s-pcie-32gb:1 train_nside32.slurm "spectral.*long"
#   sbatch --array=0-2 train_nside32.slurm "(nnhealpix|regression).*long"
source ~/torch-harmonics-healpix-paper-runs/paper/slurm/common.sh
nvidia-smi -L
run_list nside32 1 "$1"
