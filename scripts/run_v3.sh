#!/usr/bin/env bash
# Plano de experimentos incremental. Cada etapa soma uma mudança à anterior.
# Rode uma etapa por vez, compare (média de 3 seeds) e só mantenha o que ajudou.
# Uso: bash scripts/run_v3.sh 1   (roda a etapa 1; log em experiments/run_v3/etapaN.log)
set -e
cd "$(dirname "$0")/.."   # raiz do projeto
SEEDS="0 1 2"
run () {  # run <variant> <tag> [flags...]
  v=$1; tag=$2; shift 2
  for s in $SEEDS; do
    python train.py --out experiments/run_v3 --variant "$v" --seed "$s" --tag "$tag" "$@"
  done
}

case "$1" in
  0) # baseline refeito com 3 seeds (as pastas antigas não têm config.json nem todos os checkpoints)
     for v in unet kanunet wunet wkanunet; do run $v "" ; done ;;
  1) # grid da KAN cobrindo a saída do LayerNorm (~N(0,1)); mesmo nº de parâmetros
     run kanunet _g2 --grid-range 2
     run wkanunet _g2 --grid-range 2 ;;
  2) # self-attention global no gargalo (H/16) -> lesões grandes / encostando na borda
     run wunet _g2_a1 --grid-range 2 --attn 1
     run wkanunet _g2_a1 --grid-range 2 --attn 1 ;;
  3) # treino mais estável: BatchNorm nos ConvBlocks + EMA dos pesos
     run wkanunet _g2_a1_bn_ema --grid-range 2 --attn 1 --bn --ema 0.999 ;;
  4) # baixo contraste: constância de cor + augmentation de cor mais forte
     run wkanunet _g2_a1_bn_ema_cc --grid-range 2 --attn 1 --bn --ema 0.999 --color-constancy --strong-color ;;
  5) # sub-segmentação: Tversky (FN pesa 0.7, FP 0.3)
     run wkanunet _g2_a1_bn_ema_cc_tv --grid-range 2 --attn 1 --bn --ema 0.999 --color-constancy --strong-color --loss bce_tversky ;;
  6) # hipótese da borda: Haar não "dá a volta" na imagem com periodization (db4 dá)
     run wunet _haar --wave haar
     run wkanunet _haar --wave haar ;;
  7) # imagem reduzida (I↓2^k) fundida em cada nível do encoder (DAW-Mamba, seção 2.1)
     run wkanunet _pyr --img-pyramid --bs 32
     run wunet _pyr --img-pyramid --bs 32 ;;
  *) echo "uso: bash scripts/run_v3.sh <0-7>"; exit 1 ;;
esac