#!/usr/bin/env bash
# Protocolo v4: validação de 400 imagens, até 150 épocas, patience 30, 3 seeds.
# Pode ser relançado: treinos que já têm result.json são pulados.
# Uso: setsid nohup bash scripts/run_v4.sh > experiments/run_v4/run_v4.log 2>&1 &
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
# comparação principal (modelos simples)
for v in unet kanunet wunet wkanunet; do run $v ""; done
# EMA e BN separados, sobre a wkanunet simples
run wkanunet _ema --ema 0.999
run wkanunet _bn --bn
# grid e atenção, iguais às etapas 1 e 2
run kanunet _g2 --grid-range 2
run wkanunet _g2 --grid-range 2
run wunet _g2_a1 --grid-range 2 --attn 1
run wkanunet _g2_a1 --grid-range 2 --attn 1
echo "FIM"
