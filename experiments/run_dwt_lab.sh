#!/bin/bash
# Experimento dwt-lab: WKAN-UNet com a imagem convertida para CIELAB e para HVI antes da rede (o enc1 e as
# descidas com DWT trabalham nesse espaço), 3 sementes por espaço, mesma receita
# da WKAN-UNet base do artigo (batch 32). Depois: limiar escolhido na validação (eval_extra) e Dice por subgrupo
# (quartil de ΔE, contato com a borda, área) + IC pareado contra a base (analyze_exps --thr val).
#
# Uso (na raiz de um checkout da branch dwt-lab): bash experiments/run_dwt_lab.sh
# Variáveis: E (pasta com os runs e a saída), PY, SEEDS. Runs com result.json são pulados.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
E=${E:-/home/adriano/mestrado/tapi/trabalho-final/wkan-isic/experiments}
SEEDS=${SEEDS:-"0 1 2"}
NAME=dwt_lab
OUT=$E/run_$NAME
BASE=$E/run_artigo/wkanunet                     # WKAN-UNet base do artigo (batch 32, 3 sementes)
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$E/run_melhorias_geral.log"; }

train() {  # tag flags...
  local t=$1; shift
  for s in $SEEDS; do
    local d=$OUT/wkanunet${t}_s$s
    [ -f "$d/result.json" ] && { log "pula $d"; continue; }
    for try in 1 2 3; do
      log "início run_$NAME/wkanunet${t}_s$s (tentativa $try)"
      "$PY" train.py --data data --variant wkanunet --bs 32 --out "$OUT" --tag "$t" --seed "$s" "$@" \
        > "$OUT/wkanunet${t}_s$s.log" 2>&1 < /dev/null
      [ -f "$d/result.json" ] && { log "fim run_$NAME/wkanunet${t}_s$s"; break; }
    done
  done
}

log "$NAME: código em $(git log -1 --format='%h %s')"
train _lab --dwt-space lab
train _hvi --dwt-space hvi

MODELS=(--model "WKAN-UNet=$BASE" --model "WKAN-UNet + Lab=$OUT/wkanunet_lab" --model "WKAN-UNet + HVI=$OUT/wkanunet_hvi")
log "$NAME: avaliação"
PYTHONPATH=. "$PY" scripts/eval_extra.py --no-tta --cache "$E/cache_probs" --out "$E/eval_$NAME" "${MODELS[@]}" \
  --ensemble "E Lab=$OUT/wkanunet_lab" > "$E/eval_$NAME.log" 2>&1 < /dev/null
PYTHONPATH=. "$PY" scripts/analyze_exps.py --thr val --cache "$E/cache_probs" --out "$E/analysis_$NAME" "${MODELS[@]}" \
  > "$E/analysis_$NAME.log" 2>&1 < /dev/null
log "$NAME: concluído ($E/eval_$NAME/summary.md, $E/analysis_$NAME/summary.txt)"
