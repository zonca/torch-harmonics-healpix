#!/bin/bash
#SBATCH --job-name=thh-v5-gpu
#SBATCH --partition=gpupreempt
#SBATCH --qos=gpupreempt
#SBATCH --account=soap
#SBATCH --gpus=a100-pcie-40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results_v5/logs/gpu_%A_%a.out
# Spectral networks of scripts/config_list.py gpu. Checkpointed every epoch: preemption is harmless.
source ~/thh-aa/slurm/controls_common.sh
nvidia-smi -L
run_list gpu 4
