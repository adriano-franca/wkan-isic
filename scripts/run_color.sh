#!/usr/bin/env bash
# Augmentation de cor mais forte (--strong-color) na W-UNet db4, batch 32, divisão oficial.
# Referência (só muda a augmentation): experiments/run_wave_bs32/wunet_db4_s{0,1,2}.
# Uso: [WAIT_PID=<pid>] setsid nohup bash scripts/run_color.sh >> experiments/run_color/run_color.log 2>&1 < /dev/null &
#      WAIT_PID: espera esse processo terminar antes de começar (fila).
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
OUT=experiments/run_color
if [ -n "$WAIT_PID" ]; then
  echo "esperando o processo $WAIT_PID terminar ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
  echo "fila liberada ($(date))"
fi
for s in 0 1 2; do
  [ -f $OUT/wunet_scolor_s$s/result.json ] && continue   # permite retomar
  for tent in 1 2 3; do   # nova tentativa se o processo cair
    $PY train.py --data data --out $OUT --variant wunet --tag _scolor --seed $s --bs 32 --strong-color && break
    echo "!! falhou (tentativa $tent): wunet scolor seed $s"
  done
done
