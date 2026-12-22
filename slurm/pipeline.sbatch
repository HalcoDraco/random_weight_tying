#!/bin/bash
# Full pipeline for one dataset: counts (+2% check) -> LR tuning -> select -> final seeds -> report.
# Several copies of this job can run at once: they share the pool of runs through lock files.
# usage: sbatch slurm/pipeline.sbatch <gesture|cifar10> <n_workers_on_this_gpu>
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
DS=$1; NW=${2:-3}
PY=${PY:-/home/pgonzale/miniconda3/envs/drugflow/bin/python}
cd /home/pgonzale/random_weight_tying
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
nvidia-smi -L; date
$PY run.py counts --dataset $DS --verify-dense || exit 1
for phase in tune final; do
  if [ $phase = final ]; then $PY run.py select --dataset $DS || exit 1; fi
  pids=()
  for i in $(seq $NW); do
    $PY run.py $phase --dataset $DS --until-complete > logs/${SLURM_JOB_NAME:-local}-${SLURM_JOB_ID:-0}-$DS-$phase-w$i.log 2>&1 &
    pids+=($!); sleep 5
  done
  fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
  [ $fail = 0 ] || { echo "$phase: a worker failed"; exit 1; }
  echo "$phase done"; date
done
$PY run.py report --dataset $DS
date
