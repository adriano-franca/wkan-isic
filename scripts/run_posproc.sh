#!/usr/bin/env bash
# Limiar, TTA e ensemble nas W-UNet db4 batch 32 (sem treino). WAIT_PID: espera esse processo terminar.
# Uso: [WAIT_PID=<pid>] setsid nohup bash scripts/run_posproc.sh >> experiments/posproc/posproc.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
if [ -n "$WAIT_PID" ]; then
  echo "esperando o processo $WAIT_PID terminar ($(date))"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
  echo "fila liberada ($(date))"
fi
for tent in 1 2 3; do
  $PY -m scripts.posproc --runs experiments/run_wave_bs32/wunet_db4_s{0,1,2} --out experiments/posproc && break
  echo "!! falhou (tentativa $tent)"
done
