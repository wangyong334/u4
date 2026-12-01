#!/usr/bin/env bash
# Reproduce ESOD-syn with one seed: checks -> short trial run -> 100 epochs -> final test -> test of the same model on
# ESOD-real (syn2real). Both data folders must be complete: the conversion needs no GPU and takes about 20 minutes, so
# it runs outside the GPU pool.
# Stops at the first error. It can be started again after an interruption: the training continues after the last saved
# epoch. Only one copy can run at a time.
set -eo pipefail
cd "$(dirname "$0")/.."
DATA=../prepared_coco/syn
REAL=../prepared_coco/real
OUT=run/fddnet_syn
TRIAL=run/trial_syn

mkdir -p run
exec 9> run/.run_syn.lock
flock -w 30 9 || { echo "run_syn.sh is already running, nothing was started"; exit 1; }

echo "===== $(date '+%F %T') checks"
for data in "$DATA" "$REAL"; do
  if [ ! -f "$data/annotations/test.json" ]; then
    echo "$data is not complete, nothing was started"
    exit 1
  fi
  python check.py --data "$data"
done

if [ -f "$OUT/last.pt" ]; then
  echo "===== $(date '+%F %T') training, continued"
  python train.py --data "$DATA" --out "$OUT" --resume
else
  echo "===== $(date '+%F %T') trial run"
  rm -rf "$TRIAL"
  python train.py --data "$DATA" --out "$TRIAL" --epochs 1 --warmup 1 --max-sequences 60 --max-frames 5 --log-every 10
  echo "TRIAL OK"
  echo "===== $(date '+%F %T') training"
  python train.py --data "$DATA" --out "$OUT"  # stops if the folder holds files of an earlier run but no last.pt
fi

echo "===== $(date '+%F %T') final test"
python test.py --data "$DATA" --weights "$OUT/last.pt" --out "$OUT/final"

echo "===== $(date '+%F %T') syn2real"
python test.py --data "$REAL" --weights "$OUT/last.pt" --out "$OUT/syn2real"
echo "ALL DONE $(date '+%F %T')"
