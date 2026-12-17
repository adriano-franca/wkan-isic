#!/usr/bin/env bash
# Retreino final: 2694 imagens (treino + val400 + val oficial), sem validação, 150 épocas fixas,
# pesos da última época, limiar 0.5. Base wunet (sem KAN); cada mudança isolada. 3 seeds.
# Pode ser relançado: treinos com result.json são pulados.
# Uso: setsid nohup bash scripts/run_final.sh > experiments/run_final/run_final.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1   # raiz do projeto
PY=$HOME/.conda/envs/wkan_eval/bin/python
run () {  # run <tag> [flags...]
  tag=$1; shift
  for s in 0 1 2; do
    if [ -f "experiments/run_final/wunet${tag}_s${s}/result.json" ]; then echo "pulando wunet${tag}_s${s}"; continue; fi
    "$PY" -u -W ignore train.py --data data_full --out experiments/run_final --no-val --epochs 150 \
      --variant wunet --tag "$tag" --seed "$s" "$@" || echo "FALHOU wunet${tag}_s${s}"
  done
}
run ""
run _ema  --ema 0.999
run _bn   --bn
run _attn --attn 1
echo "FIM"
