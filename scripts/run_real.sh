#!/usr/bin/env bash
# Reproduce ESOD-real with one seed: data -> checks -> short trial run -> 100 epochs -> final test in a new process.
# Stops at the first error. It can be started again after an interruption: the data are not converted again, and the
# training continues after the last saved epoch. Only one copy can run at a time.
set -eo pipefail
cd "$(dirname "$0")/.."
DATA=../prepared_coco/real
OUT=run/fddnet_real
TRIAL=run/trial_real

mkdir -p run
exec 9> run/.run_real.lock
flock -w 30 9 || { echo "run_real.sh is already running, nothing was started"; exit 1; }

echo "===== $(date '+%F %T') data"
if [ ! -f "$DATA/annotations/test.json" ]; then
  python prepare_data.py --dataset real --zip ../dataset/ESOD_real.zip --out "$DATA"
fi

echo "===== $(date '+%F %T') checks"
python check.py --data "$DATA"
python check_eval.py --ann "$DATA/annotations/test.json"

if [ -f "$OUT/last.pt" ]; then
  echo "===== $(date '+%F %T') training, continued"
  python train.py --data "$DATA" --out "$OUT" --resume
else
  echo "===== $(date '+%F %T') trial run"
  rm -rf "$TRIAL"
  python train.py --data "$DATA" --out "$TRIAL" --epochs 1 --warmup 1 --max-sequences 60 --max-frames 20 --log-every 10
  echo "TRIAL OK"
  echo "===== $(date '+%F %T') training"
  python train.py --data "$DATA" --out "$OUT"  # stops if the folder holds files of an earlier run but no last.pt
fi

echo "===== $(date '+%F %T') final test"
python test.py --data "$DATA" --weights "$OUT/last.pt" --out "$OUT/final"
echo "ALL DONE $(date '+%F %T')"
