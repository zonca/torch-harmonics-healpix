#!/bin/bash
# Python environment of the jobs on Popeye. Run it once on the login node, from the clone.
set -e
module load python/3.11.11
VENV=~/torch-hh-v4-venv
python3 -m venv $VENV
source $VENV/bin/activate
pip install --upgrade pip
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # A100; V100 GPUs are not supported
pip install torch-harmonics==0.9.4 healpy==1.20.1
pip install -e ".[paper,test]"
