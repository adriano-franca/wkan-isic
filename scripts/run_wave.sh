#!/usr/bin/env bash
# Ablação da família da wavelet na W-UNet, com a NOSSA receita (igual ao run_v3) na divisão oficial.
# BS=16 -> experiments/run_wave       (referência db4 = experiments/run_v3/wunet_s*)
# BS=32 -> experiments/run_wave_bs32  (inclui db4, pois o run_v3 usou batch 16)
# Uso: BS=32 setsid nohup bash scripts/run_wave.sh >> experiments/run_wave_bs32/run_wave.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
BS=${BS:-16}
if [ "$BS" = 16 ]; then OUT=experiments/run_wave; WAVES="haar db2 sym4 bior4.4"
else OUT=experiments/run_wave_bs$BS; WAVES="db4 haar db2 sym4 bior4.4"; fi
for s in 0 1 2; do
  for w in $WAVES; do
    [ -f $OUT/wunet_$w\_s$s/result.json ] && continue   # permite retomar
    for tent in 1 2 3; do   # nova tentativa se o processo cair (ex.: segfault de worker do DataLoader)
      $PY train.py --data data --out $OUT --variant wunet --wave $w --tag _$w --seed $s --bs $BS && break
      echo "!! falhou (tentativa $tent): wunet $w seed $s"
    done
  done
done
