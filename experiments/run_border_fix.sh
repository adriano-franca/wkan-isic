#!/bin/bash
# Experimento border-fix: WKAN-UNet com padding por reflexão na entrada (--pad-reflect) e, separadamente, com
# recorte/zoom mais forte no treino (--strong-crop), 3 sementes cada, mesma receita
# da WKAN-UNet base do artigo (batch 32). Depois: limiar escolhido na validação (eval_extra) e Dice por subgrupo
# (quartil de ΔE, contato com a borda, área) + IC pareado contra a base (analyze_exps --thr val).
#
# Uso (na raiz de um checkout da branch border-fix): bash experiments/run_border_fix.sh
# As duas flags juntas: descomente a linha train _padcrop abaixo e acrescente o modelo em MODELS.
# Variáveis: E (pasta com os runs e a saída), PY, SEEDS. Runs com result.json são pulados.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
E=${E:-/home/adriano/mestrado/tapi/trabalho-final/wkan-isic/experiments}
SEEDS=${SEEDS:-"0 1 2"}
NAME=border_fix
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
train _pad --pad-reflect
train _crop --strong-crop
# train _padcrop --pad-reflect --strong-crop

MODELS=(--model "WKAN-UNet=$BASE" --model "WKAN-UNet + pad reflexão=$OUT/wkanunet_pad"
        --model "WKAN-UNet + recorte forte=$OUT/wkanunet_crop")
log "$NAME: avaliação"
PYTHONPATH=. "$PY" scripts/eval_extra.py --no-tta --cache "$E/cache_probs" --out "$E/eval_$NAME" "${MODELS[@]}" \
  --ensemble "E pad reflexão=$OUT/wkanunet_pad" > "$E/eval_$NAME.log" 2>&1 < /dev/null
PYTHONPATH=. "$PY" scripts/analyze_exps.py --thr val --cache "$E/cache_probs" --out "$E/analysis_$NAME" "${MODELS[@]}" \
  > "$E/analysis_$NAME.log" 2>&1 < /dev/null
log "$NAME: concluído ($E/eval_$NAME/summary.md, $E/analysis_$NAME/summary.txt)"
