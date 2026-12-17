#!/usr/bin/env bash
# Extensão: ResNet-18 pré-treinada + DWT somada às 4 descidas + IWT nas 4 subidas. Batch 32, divisão oficial, 3 seeds.
# Referência: experiments/run_encoder/wunet_r18_s{0,1,2} (mesma rede, IWT só na 1ª subida e sem DWT).
# Uso: setsid nohup bash scripts/run_encdwt.sh >> experiments/run_encdwt/run_encdwt.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
OUT=experiments/run_encdwt
run () {  # run <variant> <tag> <seed> [flags...]
  local v=$1 tag=$2 s=$3; shift 3
  [ -f $OUT/${v}${tag}_s$s/result.json ] && return   # permite retomar
  for tent in 1 2 3; do   # nova tentativa se o processo cair
    $PY train.py --data data --out $OUT --variant $v --tag $tag --seed $s --bs 32 --encoder resnet18 "$@" && return
    echo "!! falhou (tentativa $tent): $v$tag seed $s"
  done
}
for s in 0 1 2; do
  run wunet _r18_dwtiwt $s --enc-dwt --dec-iwt
done
