#!/usr/bin/env bash
# Modelos do artigo WKAN-UNet treinados com o PROTOCOLO DO MambaLiteUNet (receita, pré-processamento,
# augmentação, seleção por loss de validação, métricas globais a 256 px, limiar 0.5, 5 execuções),
# na divisão OFICIAL do ISIC 2018 (data_mlu: 2594/100/1000; gerar com python -m scripts.preprocess_mlu).
# Uso: setsid nohup bash scripts/run_mlu.sh > experiments/run_mlu/run_mlu.log 2>&1 < /dev/null &
set -e
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
for s in 0 1 2 3 4; do
  for v in unet kanunet wunet wkanunet; do
    [ -f experiments/run_mlu/${v}_s$s/result.json ] && continue   # permite retomar
    $PY train.py --protocol mlu --data data_mlu --out experiments/run_mlu --variant $v --seed $s
  done
done
