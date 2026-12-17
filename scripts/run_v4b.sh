#!/usr/bin/env bash
# Continuação do protocolo v4 (mesmas regras do run_v4.sh): BN + EMA juntos.
# Uso: setsid nohup bash scripts/run_v4b.sh > experiments/run_v4/run_v4b.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1   # raiz do projeto
PY=$HOME/.conda/envs/wkan_eval/bin/python
run () {  # run <variant> <tag> [flags...]
  v=$1; tag=$2; shift 2
  for s in 0 1 2; do
    if [ -f "experiments/run_v4/${v}${tag}_s${s}/result.json" ]; then echo "pulando ${v}${tag}_s${s}"; continue; fi
    "$PY" -u -W ignore train.py --data data_val400 --out experiments/run_v4 --epochs 150 --patience 30 \
      --variant "$v" --tag "$tag" --seed "$s" "$@" || echo "FALHOU ${v}${tag}_s${s}"
  done
}
run wkanunet _bn_ema --bn --ema 0.999
run wunet    _bn_ema --bn --ema 0.999
echo "FIM"
