#!/usr/bin/env bash
# Extensão: encoder ResNet-18 (até o layer3) no lugar do encoder do artigo. Batch 32, divisão oficial, 3 seeds.
#   wunet _r18      pré-treinado na ImageNet, decoder com IWT   (teste principal)
#   wunet _r18rand  mesma rede sem pré-treino                   (o ganho vem do pré-treino ou da ResNet?)
#   unet  _r18      pré-treinado, decoder sem wavelet           (a wavelet ainda ajuda?)
# Referência: experiments/run_wave_bs32/wunet_db4_s{0,1,2}.
# Uso: setsid nohup bash scripts/run_encoder.sh >> experiments/run_encoder/run_encoder.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
OUT=experiments/run_encoder
run () {  # run <variant> <tag> <seed> [flags...]
  local v=$1 tag=$2 s=$3; shift 3
  [ -f $OUT/${v}${tag}_s$s/result.json ] && return   # permite retomar
  for tent in 1 2 3; do   # nova tentativa se o processo cair
    $PY train.py --data data --out $OUT --variant $v --tag $tag --seed $s --bs 32 --encoder resnet18 "$@" && return
    echo "!! falhou (tentativa $tent): $v$tag seed $s"
  done
}
for s in 0 1 2; do
  run wunet _r18 $s
  run wunet _r18rand $s --no-pretrained
  run unet _r18 $s
done
