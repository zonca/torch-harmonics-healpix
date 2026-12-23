# Sourced by the control-campaign jobs (Popeye).
set -e
export PYTHONUNBUFFERED=1
cd ~/thh-aa
source ~/torch-hh-v4-venv/bin/activate
export PYTHONPATH=$PWD/src:$PWD/extra
export TS=/mnt/sdceph/users/zonca/torch-harmonics-healpix/test_sets_v4b
export OUT=/mnt/sdceph/users/zonca/torch-harmonics-healpix/results_v5
mkdir -p $OUT/logs
# run_list LIST NPROC: this array task's share of LIST, NPROC runs at a time
run_list() {
  python3 scripts/config_list.py $1 | awk -v n=$SLURM_ARRAY_TASK_COUNT -v i=$SLURM_ARRAY_TASK_ID '(NR-1)%n==i' |
    xargs -P $2 -I{} sh -c 'python3 scripts/train_controls.py {} --test_sets $TS --outdir $OUT 2>&1 | sed "s/^/[{}] /"'
}
