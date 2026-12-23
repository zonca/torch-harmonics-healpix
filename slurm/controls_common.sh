# Sourced by the control-campaign jobs (Popeye).
set -e
export PYTHONUNBUFFERED=1
cd ~/thh-aa
source ~/torch-hh-v4-venv/bin/activate
export PYTHONPATH=$PWD/src:$PWD/extra
export TS=/mnt/sdceph/users/zonca/torch-harmonics-healpix/test_sets_v4b
export OUT=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results_v5
mkdir -p $OUT/logs
# run_list LIST NPROC: work through LIST, NPROC runs at a time.  Finished or running
# configurations are skipped (lock files in train_controls.py), so tasks share the list.
run_list() {
  python3 scripts/config_list.py $1 |
    xargs -P $2 -I{} sh -c 'python3 scripts/train_controls.py {} --test_sets $TS --outdir $OUT 2>&1 | sed -u "s/^/[{}] /"'
}
