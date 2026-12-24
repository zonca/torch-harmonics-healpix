# Sourced by the jobs of the paper on the Popeye cluster.
set -e
export PYTHONUNBUFFERED=1
cd ~/torch-harmonics-healpix-paper-runs       # clone of this repository
source ~/torch-hh-cu126-venv/bin/activate     # made by paper/slurm/setup_venv.sh
export PYTHONPATH=$PWD/src
DATA=/mnt/sdceph/users/zonca/torch-harmonics-healpix
export TS=$DATA/test_sets_v4b                 # the archived test sets, Zenodo 25252749
export OUT=$DATA/results
mkdir -p $OUT/logs $OUT/networks
# run_list LIST N [WHICH]: work through a list of run_list.py, or its lines that match WHICH, N trainings at a time.
# Finished and running trainings are skipped (train.py), so several jobs can share a list and a preempted job can restart.
run_list() {
  python3 paper/run_list.py $1 | grep -E "${3:-.}" |
    xargs -P $2 -I{} sh -c 'python3 paper/train.py {} --test_sets $TS --outdir $OUT/networks 2>&1 | sed -u "s/^/[{}] /"'
}
