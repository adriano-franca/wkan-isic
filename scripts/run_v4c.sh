#!/usr/bin/env bash
# Protocolo v4 (val 400, até 150 épocas, patience 30, 3 seeds): W-UNet + CGA nos skips.
# Comparar com experiments/run_v4/wunet (mesmas seeds). Pode ser relançado: pula o que já terminou.
# Uso: setsid nohup bash scripts/run_v4c.sh > experiments/run_v4/run_v4c.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1   # raiz do projeto
PY=$HOME/.conda/envs/wkan_eval/bin/python
for s in 0 1 2; do
  if [ -f "experiments/run_v4/wunet_cga_s${s}/result.json" ]; then echo "pulando wunet_cga_s${s}"; continue; fi
  "$PY" -u -W ignore train.py --data data_val400 --out experiments/run_v4 --epochs 150 --patience 30 \
    --variant wunet --tag _cga --seed "$s" --cga || echo "FALHOU wunet_cga_s${s}"
done
echo "FIM"
